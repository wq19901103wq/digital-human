"""Kimi Code web tools. Pass the planner query or selected result URL over stdin."""
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from urllib.parse import urlsplit
import uuid


PROVIDER = 'kimi-code-v1'


class ServiceError(OSError):
    def __init__(self, status):
        self.status = status
        super().__init__(f'Kimi Code HTTP {status}')


def _python():
    cli = shutil.which('kimi') or Path.home() / '.local/bin/kimi'
    return Path(cli).resolve().with_name('python')


def _request(operation, value, timeout):
    try:
        result = subprocess.run([str(_python()), '-I', '-B', str(Path(__file__).resolve())],
                                input=json.dumps([operation, value]), text=True, capture_output=True,
                                timeout=min(44, timeout), check=True, cwd=Path.home(),
                                env={k: os.environ[k] for k in ('HOME', 'PATH', 'LANG', 'TMPDIR',
                                     'SSL_CERT_FILE', 'KIMI_SHARE_DIR') if k in os.environ})
        data = json.loads(result.stdout)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError('Kimi Code transport timeout') from exc
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        raise OSError('Kimi Code transport failed') from exc
    if isinstance(data, dict) and type(data.get('http_status')) is int and 400 <= data['http_status'] < 600:
        raise ServiceError(data['http_status'])
    if not isinstance(data, str):
        raise ValueError('Invalid Kimi Code response')
    return data


def _results(raw):
    if not raw.strip():
        return []
    rows = []
    for block in re.split(r'\n---\s*\n(?=Title: )', raw):
        match = re.fullmatch(r'Title: (.*?)\nDate: (.*?)\nURL: (https?://[^\n]+)\nSummary: (.*)',
                             block.strip(), re.S)
        if not match:
            continue
        title, date, url, summary = (part.strip() for part in match.groups())
        try:
            parsed = urlsplit(url)
            if not parsed.hostname or parsed.username or parsed.password or len(url) > 1350:
                continue
        except ValueError:
            continue
        snippet, _, content = summary.partition('\n\n')
        if title and (snippet or content):
            rows.append(dict(title=title[:160], date=date[:25], url=url, snippet=snippet[:500],
                             content=content[:4000]))
    if not rows:
        raise ValueError('Unrecognized Kimi Code search response')
    return rows[:6]


def search(query, timeout):
    return _results(_request('search', query, timeout))


def browse(url, timeout):
    return _request('browse', url, timeout)[:16000]


async def _invoke(operation, value):
    from kimi_cli.auth.oauth import OAuthManager
    from kimi_cli.config import load_config
    from kimi_cli.soul.toolset import KimiToolset
    from kimi_cli.tools.web.fetch import FetchURL
    from kimi_cli.tools.web.search import SearchWeb
    from kosong.message import ToolCall

    class RemoteFetch(FetchURL):
        async def __call__(self, params):
            # The default FetchURL may fall back to a direct local connection.
            return await self._fetch_with_service(params)

    config = load_config()
    runtime = SimpleNamespace(oauth=OAuthManager(config), llm=None)
    if operation == 'search':
        service, tool = config.services.moonshot_search, SearchWeb
        args = dict(query=value, limit=6, include_content=False)
    elif operation == 'browse':
        service, tool = config.services.moonshot_fetch, RemoteFetch
        args = dict(url=value)
    else:
        raise ValueError('Unknown operation')
    if not service or not service.oauth or urlsplit(service.base_url)[:2] != ('https', 'api.kimi.com'):
        raise RuntimeError('Kimi Code service unavailable')
    await runtime.oauth.ensure_fresh(runtime)
    tools = KimiToolset()
    tools.add(tool(config, runtime))
    call = ToolCall(id='call_' + uuid.uuid4().hex,
                    function=ToolCall.FunctionBody(name=tool.name, arguments=json.dumps(args)))
    result = (await tools.handle(call)).return_value
    if result.is_error:
        status = re.search(r'\bStatus: ([45]\d\d)\b', result.message)
        if status:
            return dict(http_status=int(status[1]))
    if result.is_error or not isinstance(result.output, str):
        raise RuntimeError('Kimi Code web tool failed')
    return result.output


if __name__ == '__main__':
    print(json.dumps(asyncio.run(_invoke(*json.load(sys.stdin)))))
