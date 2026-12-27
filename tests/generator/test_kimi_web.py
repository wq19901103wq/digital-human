import os
import subprocess

import pytest

from src.generator.context import kimi_web
from src.generator.group_strategy import GroupStrategyRunner


def test_search_result_contract_and_errors(monkeypatch):
    raw = ('Title: A\nDate: today\nURL: https://example.org/news\nSummary: description\n\nbody\n'
           '---\n\nTitle: B\nDate: \nURL: https://example.org/info\nSummary: short')
    monkeypatch.setattr(kimi_web, '_request', lambda op, value, timeout: raw)
    results = kimi_web.search('公开资料', 10)
    assert [r['title'] for r in results] == ['A', 'B']
    assert results[0]['content'] == 'body' and results[1]['snippet'] == 'short'
    assert kimi_web._results('') == []
    with pytest.raises(ValueError):
        kimi_web._results('unexpected protocol')


def test_timeout_is_not_an_empty_result(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired('tool', 1)
    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.raises(OSError, match='transport'):
        kimi_web.search('public topic', 1)


@pytest.mark.skipif(os.getenv('DH_LIVE_KIMI') != '1', reason='explicit public search probe only')
def test_public_search_and_remote_fetch():
    results = kimi_web.search('Python pathlib official documentation', 40)
    assert results and any('pathlib' in r['title'].lower() for r in results)
    url = next(r['url'] for r in results if GroupStrategyRunner.eligible_url(r['url']))
    assert len(kimi_web.browse(url, 40).strip()) > 80


def test_fetch_service_http_status_is_not_page_text(monkeypatch):
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs:
                        subprocess.CompletedProcess([], 0, stdout='{"http_status":403}'))
    with pytest.raises(kimi_web.ServiceError) as exc:
        kimi_web.browse('https://example.org/watch?id=1', 10)
    assert exc.value.status == 403
