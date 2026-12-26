import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from claude_lab.agent_sdk.http_server import build_http_server
from claude_lab.errors import InputError

TOKEN = "t" * 40
URL = "http://127.0.0.1:8765/mcp"
PING = {"jsonrpc": "2.0", "id": 1, "method": "ping"}


@pytest.fixture
def connect():
    """The app in this process, no port: connect(headers) gives an HTTP client for it."""
    server, security = build_http_server(TOKEN)
    app = server.streamable_http_app(transport_security=security)

    def client(**headers):
        base = {"authorization": f"Bearer {TOKEN}", "accept": "application/json, text/event-stream"}
        return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), headers=base | headers)

    client.app = app
    return client


async def test_a_client_with_the_token_can_use_the_tools(connect):
    async with (
        connect.app.router.lifespan_context(connect.app),
        connect() as http,
        Client(streamable_http_client(URL, http_client=http)) as client,
    ):
        assert (await client.call_tool("word_count", {"text": "a b c"})).content[0].text == "3"


@pytest.mark.parametrize(
    "headers,status",
    [
        ({"authorization": ""}, 401),
        ({"authorization": "Bearer wrong"}, 401),
        ({"host": "evil.example"}, 421),
        ({"origin": "https://evil.example"}, 403),
    ],
)
async def test_strangers_are_refused_before_any_tool_runs(connect, headers, status):
    async with connect.app.router.lifespan_context(connect.app), connect(**headers) as http:
        reply = await http.post(URL, json=PING)
    assert reply.status_code == status
    if status == 401:
        assert "resource_metadata" in reply.headers["www-authenticate"]  # tells the client where to sign in


def test_weak_tokens_and_plain_http_are_refused():
    with pytest.raises(InputError, match="LAB_MCP_TOKEN"):
        build_http_server("short")
    with pytest.raises(InputError, match="https"):
        build_http_server(TOKEN, public_url="http://lab.example")
    _, security = build_http_server(TOKEN, public_url="https://lab.example")
    assert "lab.example" in security.allowed_hosts
