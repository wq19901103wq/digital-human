import io
import json
import sys
import urllib.error
from types import SimpleNamespace

import pytest

from src.infrastructure import config
from src import llm


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("TEST_LLM_URL", "https://example.test/api/coding")
    monkeypatch.setenv("TEST_LLM_KEY", "secret-test-key")
    return {"llm": {"base_url_env": "TEST_LLM_URL", "api_key_env": "TEST_LLM_KEY", "max_retries": 2}}


def reply(payload=None):
    return io.BytesIO(json.dumps(payload or {"content": [{"type": "text", "text": '{"ok":true}'}], "stop_reason": "end_turn"}).encode())


def test_anthropic_uses_config_and_plain_url(settings, monkeypatch):
    calls = []
    def urlopen(request, timeout):
        calls.append((request, timeout))
        return reply()
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    client = llm.ChatClient(settings, {"model": "test", "timeout_seconds": 17, "temperature": 0.2, "max_tokens": 1234})
    assert json.loads(client.chat([{"role": "user", "content": "test"}], json_mode=True)) == {"ok": True}
    request, timeout = calls[0]
    assert request.full_url == "https://example.test/api/coding/v1/messages"
    assert timeout == 17
    body = json.loads(request.data)
    assert body["temperature"] == 0.2 and body["max_tokens"] == 1234
    assert "JSON" in body["system"]  # 只有 user 消息也须遵守 JSON 输出约束


def test_thinking_setting_changes_request_and_cache_identity(settings, monkeypatch):
    calls = []
    def urlopen(request, timeout):
        calls.append(json.loads(request.data))
        return reply()
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    default = llm.ChatClient(settings, {"model": "test"})
    disabled = llm.ChatClient(settings, {"model": "test", "thinking": {"type": "disabled"}})
    default.chat([{"role": "user", "content": "test"}])
    disabled.chat([{"role": "user", "content": "test"}])
    assert "thinking" not in calls[0]
    assert calls[1]["thinking"] == {"type": "disabled"}
    assert default.cache_identity() != disabled.cache_identity()


def test_effort_changes_anthropic_request_and_cache_identity(settings, monkeypatch):
    calls = []
    def urlopen(request, timeout):
        calls.append(json.loads(request.data))
        return reply()
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    clients = [llm.ChatClient(settings, {"model": "test", "thinking": {"type": "adaptive"},
                "output_config": {"effort": effort}}) for effort in ("low", "high")]
    for client in clients:
        client.chat([{"role": "user", "content": "test"}])
    assert [body["output_config"] for body in calls] == [{"effort": "low"}, {"effort": "high"}]
    assert clients[0].cache_identity() != clients[1].cache_identity()
    with pytest.raises(llm.LLMError, match="仅支持 Anthropic"):
        llm.ChatClient(settings, {"model": "test", "protocol": "openai",
                                 "output_config": {"effort": "low"}})


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_permanent_failures_do_not_retry_or_leak_key(settings, monkeypatch, status):
    attempts = []
    def urlopen(*args, **kwargs):
        attempts.append(1)
        raise urllib.error.HTTPError("https://example.test", status, "error", {}, io.BytesIO(b"secret-test-key"))
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(llm.time, "sleep", lambda *_: pytest.fail("permanent error must not sleep"))
    with pytest.raises(llm.LLMError, match=f"HTTP {status}") as error:
        llm.ChatClient(settings, {"model": "test"}).chat([])
    assert len(attempts) == 1 and "secret-test-key" not in str(error.value)


def test_temporary_error_retries_and_recovers(settings, monkeypatch):
    attempts, sleeps = [], []
    def urlopen(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise urllib.error.HTTPError("https://example.test", 429, "limited", {}, io.BytesIO(b"limited"))
        return reply()
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    assert llm.ChatClient(settings, {"model": "test"}).chat([])
    assert len(attempts) == 2 and sleeps == [1]


def test_timeout_retries_twice_with_configured_limit(settings, monkeypatch):
    calls, sleeps = [], []
    def urlopen(request, timeout):
        calls.append(timeout)
        raise TimeoutError("timed out")
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    with pytest.raises(llm.LLMError, match="23 秒"):
        llm.ChatClient(settings, {"model": "test", "timeout_seconds": 23}).chat([])
    assert calls == [23, 23, 23] and sleeps == [1, 2]


def test_partial_text_with_truncation_is_failure(settings, monkeypatch):
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: reply(
        {"content": [{"type": "text", "text": '{"replies":['}], "stop_reason": "max_tokens"}))
    with pytest.raises(llm.LLMError, match="截断"):
        llm.ChatClient(settings, {"model": "test"}).chat([])


@pytest.mark.parametrize('text', ['您的问题我无法回答。', '{"replies":["拒答"]}'])
def test_explicit_refusal_is_failure_without_retry(settings, monkeypatch, text):
    calls = []
    def urlopen(*args, **kwargs):
        calls.append(1)
        return reply({'content': [{'type': 'text', 'text': text}], 'stop_reason': 'refusal'})
    monkeypatch.setattr(llm.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(llm.time, 'sleep', lambda *_: pytest.fail('refusal must not retry'))
    with pytest.raises(llm.LLMRefusal, match='stop_reason=refusal') as error:
        llm.ChatClient(settings, {'model': 'test'}).chat([], json_mode=True)
    assert len(calls) == 1
    assert error.value.retryable is False


def test_reasoning_exhaustion_is_not_retried_as_network_error(settings, monkeypatch):
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: reply(
        {"content": [{"type": "thinking", "thinking": "private reasoning"}],
         "stop_reason": "end_turn", "usage": {"output_tokens": 2500}}))
    monkeypatch.setattr(llm.time, "sleep", lambda *_: pytest.fail("token limit cannot recover by retrying"))
    with pytest.raises(llm.LLMError, match="思考已用满"):
        llm.ChatClient(settings, {"model": "test", "max_tokens": 2500}).chat([])


def test_openai_has_one_retry_layer_and_honors_parameters(settings, monkeypatch):
    monkeypatch.setenv("TEST_LLM_URL", "https://example.test/v1")
    seen = {}
    def create(**kwargs):
        seen["request"] = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"ok":true}'))])
    def constructor(**kwargs):
        seen["client"] = kwargs
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=constructor))
    llm.ChatClient(settings, {"model": "test", "max_tokens": 765, "timeout_seconds": 31}).chat([], True)
    assert seen["client"]["max_retries"] == 0 and seen["client"]["timeout"] == 31
    assert seen["request"]["max_tokens"] == 765


def test_project_env_loads_without_overriding_explicit_env(tmp_path, monkeypatch):
    monkeypatch.delenv("DH_ENV_FILE", raising=False)
    monkeypatch.delenv("DH_SETTINGS_FILE", raising=False)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/settings-default.yaml").write_text("llm: {}\n")
    (tmp_path / ".env").write_text("TEST_PROJECT_KEY=from-file\nTEST_PROJECT_OVERRIDE=from-file\n")
    monkeypatch.delenv("TEST_PROJECT_KEY", raising=False)
    monkeypatch.setenv("TEST_PROJECT_OVERRIDE", "explicit")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    config.load_settings()
    assert llm.os.environ.get("TEST_PROJECT_KEY") == "from-file"
    assert llm.os.environ["TEST_PROJECT_OVERRIDE"] == "explicit"
    monkeypatch.delenv("TEST_PROJECT_KEY")


TOOLS = [dict(type='function', function=dict(name='web_search', description='Search',
    parameters=dict(type='object', properties=dict(query=dict(type='string')), required=['query'])))]


def test_openai_native_tool_only_and_reasoning_roundtrip(settings, monkeypatch):
    seen = []
    call = SimpleNamespace(id='lookup-1', type='function',
        function=SimpleNamespace(name='web_search', arguments='{"query":"Python"}'))
    responses = [SimpleNamespace(content=None, tool_calls=[call], reasoning_content='reasoning'),
                 SimpleNamespace(content='{"replies":["ok"]}', tool_calls=None)]
    def create(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=responses.pop(0))])
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=lambda **kw:
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))))
    client = llm.ChatClient(settings, dict(model='test', protocol='openai'))
    assistant = client.chat([], json_mode=True, tools=TOOLS)
    assert assistant['tool_calls'][0]['id'] == 'lookup-1'
    assert assistant['reasoning_content'] == 'reasoning'
    result = dict(role='tool', tool_call_id='lookup-1', content='found')
    final = client.chat([assistant, result], tools=TOOLS, tool_choice='none')
    assert final['content'] == '{"replies":["ok"]}'
    assert seen[0]['tools'] == TOOLS and 'response_format' not in seen[0]
    assert seen[1]['messages'] == [assistant, result] and seen[1]['tool_choice'] == 'none'


def test_anthropic_native_preserves_thinking_and_matches_tool_result_ids(settings, monkeypatch):
    seen = []
    blocks = [dict(type='thinking', thinking='reasoning', signature='signed'),
              dict(type='tool_use', id='lookup-1', name='web_search', input=dict(query='Python')),
              dict(type='tool_use', id='lookup-2', name='web_search', input=dict(query='release'))]
    responses = [dict(content=blocks, stop_reason='tool_use'),
                 dict(content=[dict(type='text', text='{"replies":["ok"]}')], stop_reason='end_turn')]
    def urlopen(request, timeout):
        seen.append(json.loads(request.data))
        return reply(responses.pop(0))
    monkeypatch.setattr(llm.urllib.request, 'urlopen', urlopen)
    client = llm.ChatClient(settings, dict(model='test'))
    assistant = client.chat([], tools=TOOLS)
    assert len(assistant['tool_calls']) == 2
    final = client.chat([assistant, dict(role='tool', tool_call_id='lookup-1', content='found'),
        dict(role='tool', tool_call_id='lookup-2', content='found2')], tools=TOOLS, tool_choice='none')
    assert final['content'] == '{"replies":["ok"]}'
    assert seen[0]['tools'][0]['input_schema'] == TOOLS[0]['function']['parameters']
    assert seen[1]['messages'][0]['content'] == blocks
    assert seen[1]['messages'][1]['content'] == [
        dict(type='tool_result', tool_use_id='lookup-1', content='found'),
        dict(type='tool_result', tool_use_id='lookup-2', content='found2')]
    assert seen[1]['tool_choice'] == dict(type='none')


@pytest.mark.parametrize('reason', ['max_tokens', 'refusal'])
def test_native_tools_do_not_bypass_provider_failure(settings, monkeypatch, reason):
    monkeypatch.setattr(llm.urllib.request, 'urlopen', lambda *a, **kw: reply(dict(
        content=[dict(type='tool_use', id='lookup-1', name='web_search', input=dict(query='Python'))],
        stop_reason=reason)))
    with pytest.raises(llm.LLMError):
        llm.ChatClient(settings, dict(model='test')).chat([], tools=TOOLS)
