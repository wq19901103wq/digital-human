"""HTTP-only transport for the unchanged, version-pinned Codex Judge client."""
from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache, wraps
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re
import selectors
import subprocess
import tempfile
from threading import Lock
import time
import uuid


MODE = 'codex_openai_http_v1'
CLI_VERSION = '0.144.1'
PROVIDER = 'digital_human_https'
CONFIG_TIMEOUT_SECONDS = 180
FEATURE_FORMAT_ATTEMPTS = 2
SESSION_CONFIG = {
    'features.apps': False,
    'features.shell_tool': False,
    'features.multi_agent': False,
    'features.goals': False,
    'features.plugins': False,
    'features.remote_plugin': False,
    'features.browser_use': False,
    'features.computer_use': False,
    'features.image_generation': False,
    'features.tool_suggest': False,
    'features.code_mode_host': False,
    'tools.view_image': False,
    'web_search': 'disabled',
}
TOOL_EVENT_TYPES = frozenset({'item.started', 'item.updated', 'item.completed',
    'tool_call', 'function_call', 'command_execution', 'mcp_tool_call', 'web_search_call'})
TOOL_ITEM_TYPES = frozenset({'tool_call', 'function_call', 'command_execution',
    'mcp_tool_call', 'web_search', 'web_search_call'})
_settings_lock = Lock()
_settings = None
_failure_details = ContextVar('codex_transport_failure_details', default=None)
_public_probe = ContextVar('codex_transport_public_probe', default=False)
SERVICE_ERROR_CODES = frozenset({'rate_limit_exceeded', 'insufficient_quota',
    'usage_limit_reached', 'invalid_api_key', 'unauthorized', 'permission_denied',
    'model_not_found', 'server_error', 'service_unavailable'})
OWNERSHIP_CACHE_ALIAS = {
    '4ded31ef62d568cfe104be5a9567017d4e6bd8765ad0461cafe2384ea44af0e4':
        '022f2513706fa7beb679f39f4d620f87efaabd6ba278a958badcb23c25bd855d',
}


class CodexTransportError(RuntimeError):
    def __init__(self, details):
        self.details = details
        super().__init__('Codex transport diagnostics: ' + json.dumps(details, sort_keys=True))


class CodexServiceBlocked(CodexTransportError):
    pass


def service_failure_reason(error):
    """Classify structured service diagnostics; credentials never auto-retry."""
    if not isinstance(error, CodexTransportError):
        return None
    detail = error.details
    signals = set(detail.get('terminal_signals', []))
    errors = detail.get('service_errors', [])
    codes = {item.get('code') for item in errors}
    statuses = {status for item in errors for status in item.get('http_statuses', [])}
    if (signals & {'authentication_error', 'permission_denied', 'unsupported_model'}
            or codes & {'invalid_api_key', 'unauthorized', 'permission_denied', 'model_not_found'}
            or statuses & {401, 403}):
        return 'service_blocked'
    if ('rate_limit' in signals or 429 in statuses
            or codes & {'rate_limit_exceeded', 'insufficient_quota', 'usage_limit_reached'}):
        return 'service_rate_limited'
    if codes & {'server_error', 'service_unavailable'} or any(status >= 500 for status in statuses):
        return 'service_unavailable'
    if _retryable_connection_diagnostics(detail):
        return 'service_unavailable'
    return None


def _plain_429(detail):
    errors = detail.get('service_errors', [])
    extra = set(detail.get('signals', [])) - {'rate_limit'}
    catalog_timeout = (detail.get('terminal_signals') == ['rate_limit']
                       and extra == {'model_catalog_error', 'request_timeout'}
                       and extra == set(detail.get('stderr_signals', []))
                       and not detail.get('connection_errors'))
    return ((not extra or catalog_timeout) and not detail.get('tool_events')
            and not detail.get('failure_kind') and bool(errors)
            and all(item.get('http_statuses') == [429]
                    and item.get('code') in (None, 'rate_limit_exceeded') for item in errors))


def retryable_connection_failure(error):
    if not isinstance(error, CodexTransportError) or isinstance(error, CodexServiceBlocked):
        return False
    return _retryable_connection_diagnostics(error.details)


def _retryable_connection_diagnostics(detail):
    if not detail.get('exit_code') or set(detail.get('signals', [])) & {
            'rate_limit', 'authentication_error', 'permission_denied',
            'unsupported_model', 'invalid_request', 'output_token_limit', 'tool_call'}:
        return False
    if any(item.get('code') in SERVICE_ERROR_CODES or item.get('http_statuses')
           for item in detail.get('service_errors', [])):
        return False
    connections = detail.get('connection_errors', {})
    if any(set(kinds) & {'tls_failure', 'proxy_connect_failure', 'operation_not_permitted'}
           for kinds in connections.values()):
        return False
    return bool(detail.get('failure_kind') == 'subprocess_timeout'
                or set(detail.get('terminal_signals', [])) & {
                    'stream_disconnected', 'request_timeout'}
                or set(connections.get('terminal', [])) & {
                    'request_send_failure', 'response_body_failure', 'stream_incomplete',
                    'dns_resolution_failure', 'connection_refused', 'connection_reset'})


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def _rpc(process, selector, pending, request, deadline):
    process.stdin.write(json.dumps(request) + '\n')
    process.stdin.flush()
    # A configuration response may span thousands of pipe reads.
    pending = bytearray(pending)
    scanned = 0
    while time.monotonic() < deadline:
        while (end := pending.find(b'\n', scanned)) >= 0:
            line = pending[:end]
            del pending[:end + 1]
            scanned = 0
            if not line.strip():
                continue
            response = json.loads(line)
            if response.get('id') == request['id']:
                if 'error' in response:
                    raise RuntimeError(f'Codex configuration preflight rejected {request["method"]}')
                return response['result'], bytes(pending)
        if not selector.select(max(0, deadline - time.monotonic())):
            break
        chunk = os.read(process.stdout.fileno(), 65536)
        if not chunk:
            raise RuntimeError(f'Codex configuration preflight exited during {request["method"]}')
        scanned = len(pending)
        pending.extend(chunk)
    raise TimeoutError(f'Codex configuration preflight timed out during {request["method"]}')


@lru_cache(maxsize=1)
def judge_executable():
    """Use the matching local client for Judge subprocesses only."""
    tools = Path(__file__).resolve().parents[2] / 'private/tools' / ('judge-' + CLI_VERSION)
    return next((str(p) for p in tools.glob('node_modules/@openai/codex-*/vendor/*/bin/codex')
                 if os.access(p, os.X_OK)), 'codex')


def _read_metadata(method, timeout_seconds=CONFIG_TIMEOUT_SECONDS, *, executable=None):
    """Read metadata only; no thread, prompt, tool, or model request is created."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('Codex metadata timeout must be positive and finite')
    if method not in {'config/read', 'account/rateLimits/read'}:
        raise ValueError('Unsupported Codex metadata method')
    with tempfile.TemporaryDirectory(prefix='dh-codex-config-') as directory, \
            tempfile.TemporaryFile() as errors, selectors.DefaultSelector() as selector:
        process = subprocess.Popen([executable or judge_executable(), 'app-server'], cwd=directory,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=errors, text=True)
        try:
            selector.register(process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout_seconds
            _, pending = _rpc(process, selector, b'', {'id': 1, 'method': 'initialize',
                'params': {'clientInfo': {'name': 'digital_human_transport', 'version': '1'},
                           'capabilities': {'experimentalApi': True}}}, deadline)
            process.stdin.write(json.dumps({'method': 'initialized'}) + '\n')
            process.stdin.flush()
            request = {'id': 2, 'method': method}
            if method == 'config/read':
                request['params'] = {'includeLayers': True, 'cwd': directory}
            response, _ = _rpc(process, selector, pending, request,
                               time.monotonic() + timeout_seconds)
            return response
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdin.close()
            process.stdout.close()


def read_config_layers():
    return _read_metadata('config/read')


def read_rate_limits(timeout_seconds=CONFIG_TIMEOUT_SECONDS):
    response = _read_metadata('account/rateLimits/read', timeout_seconds)
    if not isinstance(response, dict):
        raise RuntimeError('Codex account rate limits are unavailable')
    buckets = response.get('rateLimitsByLimitId')
    if not isinstance(buckets, dict) or not buckets:
        buckets = {'codex': response.get('rateLimits')}
    limits = []
    for limit_id, bucket in sorted(buckets.items()):
        if not isinstance(bucket, dict) or not isinstance(limit_id, str) \
                or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', limit_id):
            raise RuntimeError('Codex account rate limits are unavailable')
        limit = {'limit_id': limit_id}
        for name in ('primary', 'secondary'):
            window = bucket.get(name)
            if window is None:
                limit[name] = None
                continue
            if not isinstance(window, dict):
                raise RuntimeError('Invalid Codex account rate-limit window')
            used = window.get('usedPercent')
            if isinstance(used, bool) or not isinstance(used, (int, float)) \
                    or not math.isfinite(used) or used < 0:
                raise RuntimeError('Invalid Codex account rate-limit usage')
            safe_window = {'used_percent': used}
            for source, target in (('windowDurationMins', 'window_duration_minutes'),
                                   ('resetsAt', 'resets_at')):
                value = window.get(source)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int)
                                          or value < 0):
                    raise RuntimeError('Invalid Codex account rate-limit window')
                safe_window[target] = value
            limit[name] = safe_window
        if limit['primary'] is None and limit['secondary'] is None:
            raise RuntimeError('Codex account rate-limit windows are unavailable')
        limit['reported_limit_reached'] = (bucket['rateLimitReachedType'] is not None
            if 'rateLimitReachedType' in bucket else None)
        limits.append(limit)
    return {'rate_limits': limits, 'metadata_only': True, 'model_request_count': 0,
            'production_recovery_confirmed': False}


def provider_config(response, version=CLI_VERSION, *, expected_version=CLI_VERSION):
    """Mirror the pinned built-in provider, preserving managed endpoint overrides."""
    if version != expected_version:
        raise RuntimeError('HTTP transport requires the reviewed Codex CLI version')
    layers = response.get('layers')
    if not isinstance(layers, list):
        raise RuntimeError('Codex configuration layers are unavailable')
    retained = []
    allowed = {'mdm', 'system', 'enterpriseManaged', 'legacyManagedConfigTomlFromFile',
               'legacyManagedConfigTomlFromMdm'}
    for layer in layers:
        kind = layer['name']['type']
        if layer.get('disabledReason') or kind in {'user', 'project', 'sessionFlags'}:
            continue
        if kind not in allowed:
            raise RuntimeError('Unreviewed Codex configuration layer')
        config = layer['config']
        if config.get('features', {}).get('apps') is True:
            raise RuntimeError('Managed Codex configuration requires app integrations')
        if kind in {'legacyManagedConfigTomlFromFile', 'legacyManagedConfigTomlFromMdm'}:
            for name, expected in SESSION_CONFIG.items():
                actual = config
                for part in name.split('.'):
                    actual = actual.get(part) if isinstance(actual, dict) else None
                if actual is not None and actual != expected:
                    raise RuntimeError('Managed Codex configuration overrides tool policy: ' + name)
        if kind in {'legacyManagedConfigTomlFromFile', 'legacyManagedConfigTomlFromMdm'} and (
                'model_provider' in config):
            raise RuntimeError('Managed provider overrides the HTTP transport session flags')
        if config.get('profile') or config.get('profiles'):
            raise RuntimeError('Managed Codex profiles require a transport review')
        if PROVIDER in config.get('model_providers', {}):
            raise RuntimeError('HTTP transport provider ID already exists')
        retained.append(config)
    selected = next((config['model_provider'] for config in retained
                     if 'model_provider' in config), 'openai')
    if selected != 'openai':
        raise RuntimeError('HTTP transport cannot replace a managed custom provider')
    base_url = next((config['openai_base_url'] for config in retained
                     if 'openai_base_url' in config), None)
    if base_url is not None and (not isinstance(base_url, str) or not base_url):
        raise RuntimeError('Invalid managed OpenAI endpoint')
    config = {'name': 'OpenAI', 'wire_api': 'responses', 'requires_openai_auth': True,
              'supports_websockets': False, 'http_headers': {'version': version},
              'env_http_headers': {'OpenAI-Organization': 'OPENAI_ORGANIZATION',
                                   'OpenAI-Project': 'OPENAI_PROJECT'}}
    if base_url is not None:
        config['base_url'] = base_url
    return config


def settings():
    global _settings
    with _settings_lock:
        if _settings is None:
            version = subprocess.run([judge_executable(), '--version'], text=True, capture_output=True,
                                     check=True, timeout=CONFIG_TIMEOUT_SECONDS).stdout.strip().split()[-1]
            _settings = provider_config(read_config_layers(), version)
        return dict(_settings)


def _toml(value):
    if isinstance(value, dict):
        return '{' + ','.join(json.dumps(key) + '=' + _toml(item)
                              for key, item in value.items()) + '}'
    return json.dumps(value, ensure_ascii=False)


def judge_command(command):
    if not isinstance(command, list) or len(command) not in {18, 20}:
        return False
    if command[:8] != ['codex', 'exec', '--ephemeral', '--ignore-user-config',
                       '--ignore-rules', '--sandbox', 'workspace-write', '--cd']:
        return False
    if command[9:12] != ['--skip-git-repo-check', '--json', '--output-last-message']:
        return False
    if command[13] != '--model' or command[15] != '--config' or command[-1] != '-':
        return False
    if not re.fullmatch(r'model_reasoning_effort="[a-z]+"', command[16]):
        return False
    directory = Path(command[8]).resolve()
    if Path(command[12]).resolve().parent != directory:
        return False
    return len(command) == 18 or (command[17] == '--output-schema'
                                  and Path(command[18]).resolve().parent == directory)


def _http_statuses(text):
    explicit = re.findall(r'(?i)\b(?:status(?:\s+code)?|http(?:/\d(?:\.\d)?)?)'
                          r'\s*[:=]?\s*([45]\d{2})\b', text)
    described = re.findall(r'(?i)\b(400|401|403|429|500|502|503|504)\s+'
                           r'(?:bad request|unauthorized|forbidden|permission denied|'
                           r'too many requests|internal server error|bad gateway|'
                           r'service unavailable|gateway timeout)\b', text)
    return sorted({int(status) for status in explicit + described})


def _failure_signals(text):
    text = text.lower()
    statuses = _http_statuses(text)
    signals = {'mcp_connection_error': 'rmcp::transport' in text and 'http/request failed' in text,
               'model_catalog_error': 'failed to refresh available models' in text,
               'stream_disconnected': 'stream disconnected' in text,
               'output_token_limit': 'incomplete response' in text and 'max_output_tokens' in text,
               'request_timeout': 'timed out' in text or 'timeout' in text,
               'authentication_error': 'unauthorized' in text or 'invalid_api_key' in text
                                       or 401 in statuses,
               'rate_limit': any(phrase in text for phrase in (
                   'rate limit', 'rate_limit_exceeded', 'insufficient_quota', 'usage_limit_reached'))
                             or 429 in statuses,
               'unsupported_model': 'model' in text and any(phrase in text for phrase in (
                   'not supported', 'not available', 'does not exist', 'unknown model',
                   'model_not_found')),
               'permission_denied': 'permission denied' in text or 'permission_denied' in text
                                    or 403 in statuses,
               'invalid_request': 'invalid request' in text or '400 bad request' in text}
    return [name for name, present in signals.items() if present]


def _public_error(message):
    message = re.sub(r'(?i)bearer\s+\S+', 'Bearer [redacted]', message)
    message = re.sub(r'(?i)\b(?:sk-|eyJ)[A-Za-z0-9_.-]+', '[redacted]', message)
    message = re.sub(r'(?i)https?://\S+', '[redacted-url]', message)
    return message[:512]


def _connection_errors(text):
    text = text.lower()
    patterns = {
        'request_send_failure': ('error sending request',),
        'response_body_failure': ('error decoding response body', 'error reading a body'),
        'stream_incomplete': ('stream ended before response.completed',),
        'dns_resolution_failure': ('dns error', 'failed to lookup address',
                                   'nodename nor servname provided'),
        'connection_refused': ('connection refused',),
        'connection_reset': ('connection reset', 'connection closed before message completed'),
        'tls_failure': ('tls handshake', 'certificate verify failed', 'invalid peer certificate'),
        'proxy_connect_failure': ('proxy authentication required', 'proxy connect error',
                                  'tunnel unsuccessful'),
        'operation_not_permitted': ('operation not permitted',),
    }
    return [kind for kind, phrases in patterns.items() if any(phrase in text for phrase in phrases)]


def failure_details(result, *, public_probe=False, tool_event_check=None):
    terminal_events, messages, service_errors, tool_events = [], [], [], []
    for line in (result.stdout or '').splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if tool_event_check is not None and tool_event_check(event):
            item = event.get('item') if isinstance(event.get('item'), dict) else {}
            summary = {
                'event_type': event.get('type') if event.get('type') in TOOL_EVENT_TYPES else 'other',
                'item_type': item.get('type') if item.get('type') in TOOL_ITEM_TYPES else 'other',
            }
            if summary not in tool_events:
                tool_events.append(summary)
        if not isinstance(event, dict) or event.get('type') not in {'error', 'turn.failed'}:
            continue
        terminal_events.append(event['type'])
        error = event.get('error')
        message = str(error.get('message', '')) if isinstance(error, dict) else str(event.get('message', ''))
        messages.append(message)
        fields = error if isinstance(error, dict) else event
        statuses = _http_statuses(message)
        status = fields.get('http_status', fields.get('status_code'))
        if type(status) is int and 400 <= status <= 599:
            statuses = sorted(set(statuses + [status]))
        safe = {}
        if statuses:
            safe['http_statuses'] = statuses
        code = fields.get('code')
        if isinstance(code, str) and code in SERVICE_ERROR_CODES:
            safe['code'] = code
        request_id = fields.get('request_id')
        if request_id is None:
            match = re.search(r'(?i)\brequest[_ ]id\s*[:=]\s*'
                              r'([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}'
                              r'|req_[A-Za-z0-9_-]{1,96})\b', message)
            request_id = match.group(1) if match else None
        if isinstance(request_id, str) and re.fullmatch(
                r'[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}|req_[A-Za-z0-9_-]{1,96}',
                request_id):
            safe['request_id'] = request_id
        if safe and safe not in service_errors:
            service_errors.append(safe)
    terminal_text = '\n'.join(messages)
    stderr = result.stderr or ''
    details = {'exit_code': result.returncode, 'terminal_events': terminal_events,
               'signals': _failure_signals(terminal_text + '\n' + stderr),
               'terminal_signals': _failure_signals(terminal_text),
               'stderr_signals': _failure_signals(stderr)}
    if tool_events:
        details.update(failure_kind='tool_call', tool_events=tool_events)
        details['signals'].append('tool_call')
    if service_errors:
        details['service_errors'] = service_errors
    connection_errors = {source: kinds for source, text in
                         (('terminal', terminal_text), ('stderr', stderr))
                         if (kinds := _connection_errors(text))}
    if connection_errors:
        details['connection_errors'] = connection_errors
    if public_probe:
        details['public_probe_errors'] = [_public_error(message) for message in messages[:3]]
    return details


class _TransportSubprocess:
    _digital_human_transport = MODE

    def __init__(self, original, receipt_directory, provenance, *, feature_format_retry=True,
                 tracing=None, stop_on_service_failure=False, diagnostic_directory=None,
                 tool_event_check=None):
        self._original = original
        self.executable = None
        self._receipt_directory = receipt_directory
        self._provenance = provenance
        self._feature_format_retry = feature_format_retry
        self._tracing = tracing
        self._stop_on_service_failure = stop_on_service_failure
        self._diagnostic_directory = diagnostic_directory
        self._tool_event_check = tool_event_check
        self._service_lock = Lock()
        self._blocked = None
        self.defer_single_429 = None
        self.adaptive_429 = False
        self._cooldowns = 0
        self._retry_pending = False
        self._receipt_lock = Lock()
        self._recorded = False
        self._instructions = ContextVar('codex_judge_developer_instructions', default=None)

    @contextmanager
    def instructions(self, content):
        if not isinstance(content, str) or not content.strip():
            raise ValueError('Judge developer instructions must be nonempty text')
        token = self._instructions.set(content)
        try:
            if self._tracing is not None:
                self._tracing.note('judge_instructions', {'role': 'developer', 'content': content})
            yield
        finally:
            self._instructions.reset(token)

    def __getattr__(self, name):
        return getattr(self._original, name)

    def raise_if_blocked(self):
        with self._service_lock:
            if self._blocked is not None:
                raise CodexServiceBlocked(self._blocked)

    def run(self, command, **kwargs):
        is_judge = judge_command(command)
        if self.executable and (is_judge or command == ['codex', '--version']):
            kwargs['executable'] = self.executable
        if not is_judge:
            return self._original.run(command, **kwargs)
        self.raise_if_blocked()
        config = settings()
        with self._receipt_lock:
            if not self._recorded and self._receipt_directory is not None:
                self._receipt_directory.mkdir(parents=True, exist_ok=True)
                value = {'schema': 1, 'mode': MODE, 'codex_cli_version': CLI_VERSION,
                         'provider_sha256': _digest(config), 'supports_websockets': False,
                         'session_config': dict(SESSION_CONFIG),
                         'ownership_cache_aliases': dict(OWNERSHIP_CACHE_ALIAS),
                         'private_failure_diagnostics': self._diagnostic_directory is not None,
                         'stop_on_service_failure': self._stop_on_service_failure,
                         'retry_single_429': self.defer_single_429 is not None,
                         'adaptive_429': self.adaptive_429,
                         'feature_format_retry': {'enabled': self._feature_format_retry,
                             'max_attempts': FEATURE_FORMAT_ATTEMPTS if self._feature_format_retry else 1,
                             'scope': 'registered_validator_with_schema', 'exception': 'ValueError'},
                         'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         'created_at': time.time(), 'pid': os.getpid(), **self._provenance}
                with (self._receipt_directory / (uuid.uuid4().hex + '.json')).open('x') as output:
                    json.dump(value, output, ensure_ascii=False, sort_keys=True)
                self._recorded = True
        overrides = ['--config', f'model_provider="{PROVIDER}"', '--config',
                     f'model_providers.{PROVIDER}=' + _toml(config)]
        for name, value in SESSION_CONFIG.items():
            overrides += ['--config', name + '=' + _toml(value)]
        instructions = self._instructions.get()
        if instructions is not None:
            overrides += ['--config', 'developer_instructions=' + _toml(instructions)]
        _failure_details.set(None)
        try:
            result = self._original.run(command[:-1] + overrides + ['-'], **kwargs)
        except subprocess.TimeoutExpired as error:
            captured = [value.decode('utf-8', errors='replace') if isinstance(value, bytes) else value
                        for value in (error.stdout, error.stderr)]
            detail = failure_details(subprocess.CompletedProcess([], 124,
                stdout=captured[0], stderr=captured[1]), public_probe=_public_probe.get(),
                tool_event_check=self._tool_event_check)
            detail.update(exit_code_source='client_timeout', failure_kind='subprocess_timeout',
                          timeout_seconds=error.timeout)
            if 'request_timeout' not in detail['signals']:
                detail['signals'].append('request_timeout')
            self._record_failure(detail, subprocess.CompletedProcess([], 124,
                stdout=captured[0], stderr=captured[1]))
            raise
        if result is not None:
            detail = failure_details(result, public_probe=_public_probe.get(),
                                     tool_event_check=self._tool_event_check)
            if result.returncode or detail.get('tool_events'):
                self._record_failure(detail, result)
        return result

    def _record_failure(self, detail, result=None):
        if self._diagnostic_directory is not None and result is not None:
            directory = Path(self._diagnostic_directory)
            name = uuid.uuid4().hex + '.json'
            diagnostics = failure_details(result, public_probe=True,
                                          tool_event_check=self._tool_event_check)
            try:
                directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                with (directory / name).open('x', encoding='utf-8') as output:
                    json.dump(dict(schema=1, created_at=time.time(), **diagnostics), output,
                              ensure_ascii=False, sort_keys=True)
            except OSError as error:
                detail['private_diagnostic_error'] = {'errno': error.errno}
            else:
                detail['private_diagnostic_ref'] = name
        _failure_details.set(detail)
        blocking = service_failure_reason(CodexTransportError(detail)) is not None
        if self._stop_on_service_failure and blocking:
            with self._service_lock:
                if (self._blocked is None and self.defer_single_429 and not self._retry_pending
                        and self._cooldowns < (3 if self.adaptive_429 else 1) and _plain_429(detail)):
                    self._retry_pending = True
                    self._cooldowns += 1
                    self.defer_single_429(60 * self._cooldowns, slow_down=self.adaptive_429)
                    detail['retry_after_cooldown'] = True
                elif self._blocked is None:
                    self._blocked = detail
        if self._tracing is not None:
            self._tracing.note('codex_transport_failure', detail)

    def retry_succeeded(self):
        with self._service_lock:
            self._retry_pending = False


def _install_failure_diagnostics(module):
    original = getattr(module.CodexJudgeClient, '_run', None)
    if not callable(original) or getattr(original, '_digital_human_failure_diagnostics', False):
        return

    @wraps(original)
    def run(client, prompt, schema=None):
        for attempt in range(2):
            token = _failure_details.set(None)
            try:
                response = original(client, prompt, schema)
                if attempt:
                    module.subprocess.retry_succeeded()
                return response
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                detail = _failure_details.get()
                if detail is None:
                    raise
                if attempt or not detail.get('retry_after_cooldown'):
                    raise CodexTransportError(detail) from error
                # Re-enter the original client so the retry pays the normal request budget.
                module.subprocess.raise_if_blocked()
            finally:
                _failure_details.reset(token)

    run._digital_human_failure_diagnostics = True
    module.CodexJudgeClient._run = run


def _install_feature_format_retry(module):
    original = module.CodexJudgeClient.run
    if getattr(original, '_digital_human_format_retry', False):
        return

    @wraps(original)
    def run(client, prompt, schema=None):
        validator = module.cache._validator.get()
        if schema is None or validator is None:
            return original(client, prompt, schema)
        for attempt in range(FEATURE_FORMAT_ATTEMPTS):
            raw = original(client, prompt, schema)
            try:
                if validator(raw) is False:
                    raise ValueError('Judge feature response rejected by its registered validator')
            except ValueError as error:
                module.tracing.note('codex_response_validation', {'valid': False,
                    'attempt': attempt + 1, 'max_attempts': FEATURE_FORMAT_ATTEMPTS,
                    'error_type': type(error).__name__})
                if attempt + 1 == FEATURE_FORMAT_ATTEMPTS:
                    raise
            else:
                module.tracing.note('codex_response_validation', {'valid': True,
                    'attempt': attempt + 1, 'max_attempts': FEATURE_FORMAT_ATTEMPTS})
                return raw

    run._digital_human_format_retry = True
    module.CodexJudgeClient.run = run


def _install_request_cache_aliases(module):
    """The pinned ownership edit only passes explicit background to extraction.

    Its empty-background request is unchanged. Full prompts, schemas, clients,
    stages, partitions and sampling epochs still participate in cache keys.
    Unknown source bytes are never normalized, including later ownership edits.
    """
    aliases = getattr(getattr(module, 'cache', None), '_CODE_DIGEST_ALIASES', None)
    if aliases is not None:
        for current, previous in OWNERSHIP_CACHE_ALIAS.items():
            if current in aliases and aliases[current] != previous:
                raise RuntimeError('Conflicting ownership request cache compatibility')
            aliases[current] = previous


def _install_instruction_identity(module):
    original = getattr(module.CodexJudgeClient, 'cache_identity', None)
    if not callable(original) or getattr(original, '_digital_human_instructions', False):
        return

    @wraps(original)
    def identity(client):
        value = original(client)
        instructions = module.subprocess._instructions.get()
        if instructions is not None:
            value = {**value, 'judge_instructions': {'role': 'developer', 'content': instructions}}
        return value

    identity._digital_human_instructions = True
    module.CodexJudgeClient.cache_identity = identity


def install(module=None, *, expected_root=None, receipt_directory=None, provenance=None,
            feature_format_retry=True, stop_on_service_failure=False, diagnostic_directory=None):
    """Patch only the authenticated Judge module for the entire worker lifetime."""
    if module is None:
        from . import corrected as module
    if expected_root is not None and not Path(module.__file__).resolve().is_relative_to(
            Path(expected_root).resolve()):
        raise RuntimeError('Codex transport target is outside the authenticated runtime')
    if not callable(getattr(getattr(module, 'CodexJudgeClient', None), 'run', None)):
        raise RuntimeError('Codex transport target has no pinned Judge client')
    diagnostic_directory = Path(diagnostic_directory).resolve() if diagnostic_directory is not None else None
    _install_request_cache_aliases(module)
    if getattr(module.subprocess, '_digital_human_transport', None) == MODE:
        if module.subprocess._feature_format_retry != feature_format_retry:
            raise RuntimeError('Codex transport retry policy cannot change during a worker lifetime')
        if module.subprocess._stop_on_service_failure != stop_on_service_failure:
            raise RuntimeError('Codex transport service policy cannot change during a worker lifetime')
        if module.subprocess._diagnostic_directory != diagnostic_directory:
            raise RuntimeError('Codex transport diagnostic directory cannot change during a worker lifetime')
        return
    if feature_format_retry:
        _install_feature_format_retry(module)
    elif getattr(module.CodexJudgeClient.run, '_digital_human_format_retry', False):
        raise RuntimeError('Codex transport target already has a feature format retry wrapper')
    _install_failure_diagnostics(module)
    module.subprocess = _TransportSubprocess(module.subprocess,
        Path(receipt_directory) if receipt_directory is not None else None, provenance or {},
        feature_format_retry=feature_format_retry, tracing=getattr(module, 'tracing', None),
        stop_on_service_failure=stop_on_service_failure, diagnostic_directory=diagnostic_directory,
        tool_event_check=getattr(getattr(module, 'runtime', None), '_event_has_tool_call', None))
    executable = judge_executable()
    if executable != 'codex':
        module.subprocess.executable = executable
    _install_instruction_identity(module)


def instructions(content):
    from . import corrected
    install()
    return corrected.subprocess.instructions(content)


def check_available(module=None):
    if module is None:
        from . import corrected as module
    if getattr(module.subprocess, '_digital_human_transport', None) == MODE:
        module.subprocess.raise_if_blocked()


def client(config):
    from .corrected import CodexJudgeClient
    install()
    return CodexJudgeClient(config)


def probe(model, *, reasoning_effort='low', timeout_seconds=180):
    """One explicit public-prompt request; never uses project cases or result cache."""
    started = time.monotonic()
    config = settings()
    preflight_seconds = time.monotonic() - started
    judge = client({'provider': 'codex_cli', 'model': model,
                    'reasoning_effort': reasoning_effort, 'timeout_seconds': timeout_seconds,
                    'codex_cli_version': CLI_VERSION})
    started = time.monotonic()
    _failure_details.set(None)
    token = _public_probe.set(True)
    try:
        raw = judge._run('Return only the JSON object {"ok":true}. Do not use tools.',
                         {'type': 'object', 'properties': {'ok': {'type': 'boolean'}},
                          'required': ['ok'], 'additionalProperties': False})
    except RuntimeError as error:
        if _failure_details.get() is None:
            raise
        raise RuntimeError('Codex transport probe failed: ' +
                           json.dumps(_failure_details.get(), sort_keys=True)) from error
    finally:
        _public_probe.reset(token)
    if json.loads(raw) != {'ok': True}:
        raise RuntimeError('Codex transport probe returned an unexpected response')
    return {'model': model, 'mode': MODE, 'preflight_seconds': preflight_seconds,
            'request_seconds': time.monotonic() - started, 'provider_sha256': _digest(config),
            'session_config': dict(SESSION_CONFIG),
            'model_request_count': 1, 'project_case_count': 0}
