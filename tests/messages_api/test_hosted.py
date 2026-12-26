import json

import anthropic
import httpx2 as httpx
import pytest

from claude_lab.errors import LabError
from claude_lab.messages_api import hosted

NOW = "2026-12-26T10:00:00Z"
AGENT = hosted.HostedAgent("agent_1", 3, "env_1")


def message(n, text):
    return {"id": f"e{n}", "type": "agent.message", "processed_at": NOW, "content": [{"type": "text", "text": text}]}


def tool(n, permission):
    return {
        "id": f"e{n}", "type": "agent.tool_use", "name": "bash", "input": {"command": "ls"}, "processed_at": NOW,
        "evaluated_permission": permission,
    }  # fmt: skip


def idle(n, reason):
    extra = {"event_ids": ["e2"]} if reason == "requires_action" else {}
    return {"id": f"e{n}", "type": "session.status_idle", "processed_at": NOW, "stop_reason": {"type": reason, **extra}}


class Service:
    """The hosted service over a fake network: one list of events for each time the stream is opened."""

    def __init__(self, *streams, history=()):
        self.streams, self.history, self.sent, self.created = list(streams), list(history), [], []
        http = httpx.Client(transport=httpx.MockTransport(self.handle))
        self.client = anthropic.Anthropic(api_key="test", max_retries=0, http_client=http)

    def handle(self, request):
        path = request.url.path
        if path.endswith("/stream"):
            events = self.streams.pop(0)
            if events is None:
                raise httpx.ConnectError("down")
            body = "".join(f"event: message\ndata: {json.dumps(e)}\n\n" for e in events)
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        if path.endswith("/events") and request.method == "GET":
            return httpx.Response(200, json={"data": self.history, "next_page": None})
        body = json.loads(request.content)
        if path.endswith("/events"):
            self.sent += body["events"]
            return httpx.Response(200, json={"data": []})
        self.created.append((path, body))
        return httpx.Response(200, json={"id": f"id_{len(self.created)}", "version": 1, "type": "x"})

    def run(self, **options):
        return hosted.run(self.client, AGENT, "task", max_cost_usd=0.5, sleep=lambda _: None, **options)


def test_a_task_runs_on_the_pinned_version_with_a_budget():
    service = Service([message(1, "working"), tool(2, "allow"), message(3, "42 files"), idle(4, "end_turn")])
    result = service.run()
    assert (result.text, result.stop_reason, result.tools_used) == ("42 files", "end_turn", ["bash"])
    (_, session), (sent,) = service.created[0], service.sent
    assert session["agent"] == {"type": "agent", "id": "agent_1", "version": 3}
    assert session["budget"]["max_list_cost"] == {"amount": "50", "currency": "USD"}
    assert sent["content"][0]["text"] == "task"


@pytest.mark.parametrize("approve,answer", [(None, "deny"), (lambda name, args: args["command"] == "ls", "allow")])
def test_a_paused_call_is_answered_and_idle_is_then_not_the_end(approve, answer):
    service = Service([tool(2, "ask"), idle(3, "requires_action"), message(4, "done"), idle(5, "end_turn")])
    assert service.run(approve=approve).text == "done"
    assert service.sent[1] == {"type": "user.tool_confirmation", "tool_use_id": "e2", "result": answer}


def test_events_missed_while_disconnected_are_read_once():
    seen, missed = tool(1, "allow"), message(2, "result")
    service = Service([seen], None, [idle(3, "end_turn")], history=[seen, missed])
    result = service.run()
    assert result.text == "result" and result.tools_used == ["bash"]
    assert [e["type"] for e in service.sent] == ["user.message"]  # the task is not sent again


def test_a_session_that_is_given_up_is_interrupted():
    service = Service(*[[]] * 6)
    with pytest.raises(LabError, match="id_1"):
        service.run()
    assert service.sent[-1] == {"type": "user.interrupt"}


def test_agent_and_environment_are_created_once_per_model(tmp_path):
    service, saved = Service(), tmp_path / "x" / "agent.json"
    first = hosted.setup(service.client, model="claude-haiku-5-5", saved=saved)
    assert hosted.setup(service.client, model="claude-haiku-5-5", saved=saved) == first
    assert [path.rsplit("/")[-1] for path, _ in service.created] == ["environments", "agents"]
    assert service.created[0][1]["config"]["networking"]["type"] == "limited"
    hosted.setup(service.client, model="claude-opus-5-6", saved=saved)
    assert len(service.created) == 4
