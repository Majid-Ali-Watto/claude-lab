"""The same MCP server over Streamable HTTP, for clients that cannot start a process on this machine.

An open port can be reached by others, so three checks come before any tool runs:
- token:  no valid bearer token gives 401, a token without the needed scope 403
- Host:   a web page can point its own domain at 127.0.0.1 (DNS rebinding); the Host header gives it away
- Origin: browsers send it, MCP clients do not; an unknown one is refused

It listens on 127.0.0.1 only. For other machines put a proxy with HTTPS in front and pass its address as public_url.
"""

import hmac
from urllib.parse import urlsplit

from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import TransportSecuritySettings

from claude_lab.agent_sdk.stdio_server import build_server
from claude_lab.errors import InputError

SCOPE = "tickets"
MIN_TOKEN_CHARS = 32


class SharedToken(TokenVerifier):
    """One token for everybody: enough for a lab. For real users check a token from your sign-in service here
    (signature, expiry, and that it was issued for this server), so each has their own scopes and can be removed."""

    def __init__(self, token: str, resource: str):
        self._token, self._resource = token.encode(), resource

    async def verify_token(self, token: str) -> AccessToken | None:
        if not hmac.compare_digest(token.encode(), self._token):  # takes equally long for every wrong token
            return None
        return AccessToken(token=token, client_id="lab", scopes=[SCOPE], resource=self._resource)


def build_http_server(
    token: str, *, port: int = 8765, public_url: str | None = None
) -> tuple[MCPServer, TransportSecuritySettings]:
    if len(token) < MIN_TOKEN_CHARS:
        raise InputError(f"Set LAB_MCP_TOKEN to {MIN_TOKEN_CHARS}+ random characters: openssl rand -hex 32")
    local = f"http://127.0.0.1:{port}"
    public = urlsplit(public_url or local)
    if public_url and (public.scheme != "https" or not public.netloc):
        raise InputError("--public-url must start with https://, or the token travels unencrypted.")
    base = f"{public.scheme}://{public.netloc}"
    resource = f"{base}/mcp"
    server = build_server(
        token_verifier=SharedToken(token, resource),
        auth=AuthSettings.model_validate(
            {
                "issuer_url": base,  # a real server names its sign-in service here
                "resource_server_url": resource,
                "required_scopes": [SCOPE],
                "validate_token_resource": True,  # refuse a token that was issued for another server
            }
        ),
    )
    security = TransportSecuritySettings(
        allowed_hosts=[public.netloc, f"127.0.0.1:{port}", f"localhost:{port}"],
        allowed_origins=[base, f"http://localhost:{port}"],
    )
    return server, security


def serve(token: str, *, port: int = 8765, public_url: str | None = None) -> None:
    server, security = build_http_server(token, port=port, public_url=public_url)
    server.run("streamable-http", host="127.0.0.1", port=port, transport_security=security)
