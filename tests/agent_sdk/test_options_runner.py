import pytest
from claude_agent_sdk import CLINotFoundError, ProcessError
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from pydantic import SecretStr

from claude_lab.agent_sdk import mcp_servers
from claude_lab.agent_sdk.options import AgentConfig, build_options, sdk_env
from claude_lab.agent_sdk.runner import run_agent, run_agent_sync, stream_agent
from claude_lab.config import Feature, Settings
from claude_lab.errors import AgentRunError, FeatureDisabledError
from tests.agent_sdk.conftest import FakeQuery, assistant, result_message


def test_options_have_safe_defaults(sdk_settings):
    o = build_options(AgentConfig(), sdk_settings)
    assert (
        o.permission_mode == "dontAsk"
        and o.max_turns == 8
        and o.max_budget_usd == 0.5
        and o.model == "claude-haiku-5-5"
    )


def test_sdk_auth_uses_token_and_blanks_the_api_key(sdk_settings):
    env = build_options(AgentConfig(), sdk_settings).env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-token-1234567890" and env["ANTHROPIC_API_KEY"] == ""


def test_api_key_never_reaches_the_sdk_process():
    s = Settings(_env_file=None, lab_feature=Feature.SDK, anthropic_api_key="sk-ant-should-not-leak")
    env = sdk_env(s)
    assert "sk-ant-should-not-leak" not in env.values() and env["CLAUDE_CODE_OAUTH_TOKEN"] == ""


def test_the_token_in_env_is_only_used_without_a_login(sdk_settings, tmp_path):
    """It expires: a stale one must not replace a login that works."""
    (tmp_path / "claude-config").mkdir()
    (tmp_path / "claude-config" / ".credentials.json").write_text("{}")
    assert build_options(AgentConfig(), sdk_settings).env["CLAUDE_CODE_OAUTH_TOKEN"] == ""


def test_awaitdecision_token_goes_in_the_environment_not_the_arguments(sdk_settings):
    s = sdk_settings.model_copy(update={"awaitdecision_token": SecretStr("ad-secret")})
    servers = mcp_servers.awaitdecision(s)
    options = build_options(AgentConfig(mcp_servers=servers), s)
    transport = SubprocessCLITransport(prompt="hi", options=options)
    transport._cli_path = "claude"  # normally found by connect()
    command = " ".join(transport._build_command())
    assert "Bearer ${AWAITDECISION_TOKEN}" in command and "ad-secret" not in command
    assert options.env["AWAITDECISION_TOKEN"] == "ad-secret"
    assert "AWAITDECISION_TOKEN" not in build_options(AgentConfig(), s).env  # only when the server is used


def test_sdk_needs_the_flag(messages_settings):
    with pytest.raises(FeatureDisabledError, match="LAB_FEATURE=sdk"):
        build_options(AgentConfig(), messages_settings)


def test_config_reaches_options(sdk_settings):
    cfg = AgentConfig(
        allowed_tools=["Read"],
        output_format={"type": "json_schema", "schema": {}},
        setting_sources=["project"],
        resume="abc",
        fork_session=True,
        checkpoints=True,
        effort="low",
        fallback_model="claude-sonnet-5-5",
    )
    o = build_options(cfg, sdk_settings)
    assert (
        o.allowed_tools,
        o.setting_sources,
        o.resume,
        o.fork_session,
        o.enable_file_checkpointing,
        o.effort,
        o.fallback_model,
    ) == (["Read"], ["project"], "abc", True, True, "low", "claude-sonnet-5-5")


async def test_run_collects_text_tools_cost_and_session(sdk_settings, fake_ok):
    r = await run_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=fake_ok)
    assert (r.text, r.tools_used, r.session_id, r.cost_usd, r.num_turns) == ("final words", ["Grep"], "s-1", 0.01, 2)
    assert fake_ok.calls[0]["prompt"] == "hi"


async def test_stream_yields_events_in_order(sdk_settings, fake_ok):
    kinds = [e.kind async for e in stream_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=fake_ok)]
    assert kinds == ["text", "tool_use", "text", "result"]


async def test_callbacks_force_streaming_input(sdk_settings):
    async def allow(*a):
        return None

    fake = FakeQuery(result_message())
    await run_agent("hi", AgentConfig(can_use_tool=allow), settings=sdk_settings, query_fn=fake)
    assert not isinstance(fake.calls[0]["prompt"], str)


async def test_limit_errors_raise_with_the_reason(sdk_settings):
    fake = FakeQuery(result_message("", is_error=True, subtype="error_max_turns"))
    r = await run_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=fake)
    with pytest.raises(AgentRunError, match="error_max_turns"):
        r.raise_for_error()


async def test_a_run_that_hit_a_limit_keeps_its_cost(sdk_settings):
    class Limited(FakeQuery):
        """As the SDK does it: the result first, then an error about the same."""

        async def __call__(self, **kw):
            yield result_message("", is_error=True, subtype="error_max_turns", cost=0.4)
            raise ProcessError("failed", exit_code=1, stderr="Claude Code returned an error result")

    r = await run_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=Limited())
    assert r.failed and r.cost_usd == 0.4


async def test_missing_cli_and_process_errors_are_wrapped(sdk_settings):
    with pytest.raises(AgentRunError, match="not found"):
        await run_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=FakeQuery(error=CLINotFoundError("x")))
    err = ProcessError("failed", exit_code=1, stderr="bad token=abcdefgh123456")
    with pytest.raises(AgentRunError) as info:
        await run_agent("hi", AgentConfig(), settings=sdk_settings, query_fn=FakeQuery(error=err))
    assert "abcdefgh" not in str(info.value) and "code 1" in str(info.value)


def test_sync_wrapper(sdk_settings, fake_ok):
    assert run_agent_sync("hi", AgentConfig(), settings=sdk_settings, query_fn=fake_ok).text == "final words"
    assert assistant  # imported helper is used elsewhere


def test_runs_are_isolated_from_user_settings_and_mcp_servers(sdk_settings):
    o = build_options(AgentConfig(), sdk_settings)
    assert o.setting_sources == [] and o.strict_mcp_config
