"""The private dashboard only records explicit approval of a displayed draft."""
import json
import os
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from src.dashboard import approvals, auth, report
from test_dashboard_auth import private_server as _private_server
from test_report import _run, _write

private_server = _private_server
ROW = dict(case_id='c-1', chat_type='group', context=[dict(sender='A', text='Want tea?', is_self=False)],
           status='ok', human_reply=['human reply'], baseline_replies=['maybe'], candidate_replies=['yes', 'please'])
URL = '/api/approvals/demo/test-run'
PAGE = '/instances/demo/experiments/test-run/index.html'


def post(base, data, **headers):
    fields = {'Content-Type': 'application/json', 'Origin': base, 'X-DH-Action': 'approve-reply', **headers}
    with urlopen(Request(base + URL, headers=fields, data=json.dumps(data).encode()), timeout=5) as response:
        assert response.status == 204


def tokens(html):
    return {side: token for token, side in re.findall(r'data-approval="([a-f0-9]+)" data-side="(\w+)"', html)}


def test_independent_approvals_are_private_persistent_and_reversible(private_server):
    base, root, _ = private_server
    exp, _ = _run(root, records=[ROW])
    original = (exp / 'cases.jsonl').read_bytes()
    html = urlopen(base + PAGE).read().decode()
    ids = tokens(html)
    assert ids.keys() == {'baseline', 'candidate'}
    revision = report.live_payload(exp.parent.parent, exp.name)['cases_revision']
    draft = dict(case_id='c-1', side='candidate', token=ids['candidate'], approved=True)
    post(base, draft)
    folder = approvals.directory(exp)
    path = folder / (ids['candidate'] + '.json')
    item = json.loads(path.read_bytes())
    assert item['context'] == ROW['context'] and item['replies'] == ['yes', 'please']
    assert item['source']['generator_ref'] == 'candidate' and item['source']['case_id'] == 'c-1'
    assert item['author'] == 'ai' and item['label'] == 'owner_approved' and 'human_reply' not in item
    assert path.stat().st_mode & 0o077 == 0
    post(base, draft)
    assert item == json.loads(path.read_bytes())
    payload = report.live_payload(exp.parent.parent, exp.name, cases_revision=revision)
    assert payload['regions']['cases'].count('aria-pressed="true"') == 1
    post(base, dict(draft, side='baseline', token=ids['baseline']))
    assert urlopen(base + PAGE).read().decode().count('aria-pressed="true"') == 2
    for method in ('GET', 'HEAD'):
        with pytest.raises(HTTPError) as exc:
            urlopen(Request(base + '/' + path.relative_to(root).as_posix(), method=method))
        assert exc.value.code == 403
    post(base, dict(draft, approved=False))
    assert not path.exists() and len(list(folder.glob('*.json'))) == 1
    assert (exp / 'cases.jsonl').read_bytes() == original


def test_cannot_submit_a_different_reply_or_write_cross_origin(private_server):
    base, root, credentials = private_server
    exp, run = _run(root, records=[ROW])
    token = tokens(report._cases_html(run))['candidate']
    data = dict(case_id='c-1', side='candidate', token=token, approved=True)
    for patch, headers, code in [
        ({}, {'X-Forwarded-For': '127.0.0.1'}, 401),
        ({}, {'Origin': 'https://other.invalid'}, 401),
        ({}, {'Origin': 'https://other.invalid', 'Authorization': auth.authorization(credentials)}, 403),
        ({}, {'X-DH-Action': ''}, 403),
        ({'approved': 'false'}, {}, 400), ({'replies': ['changed']}, {}, 400),
        ({'side': 'human'}, {}, 409), ({'side': 'baseline'}, {}, 409),
        ({'case_id': 'another'}, {}, 409), ({'token': '../bad'}, {}, 409),
    ]:
        with pytest.raises(HTTPError) as exc:
            post(base, {**data, **patch}, **headers)
        assert exc.value.code == code
    with (exp / 'cases.jsonl').open('a') as stream:
        stream.write('\n' + json.dumps(dict(ROW, candidate_replies=['updated'])) + '\n')
    with pytest.raises(HTTPError) as exc:
        post(base, data)
    assert exc.value.code == 409 and not approvals.directory(exp).exists()


def test_judge_uses_the_single_generated_answer_and_its_context(private_server):
    base, root, credentials = private_server
    exp, run = _run(root, kind='judge_eval', records=[dict(case_id='c-1', status='ok')])
    _write(run['instance_dir'] / 'judge_eval/calibration-pack/pack.json',
           dict(c0_gen_version='source-gen', rows=[dict(ROW, ai_replies=['draft'])]))
    ids = tokens(report._cases_html(run))
    assert ids.keys() == {'ai'}
    post(base, dict(case_id='c-1', side='ai', token=ids['ai'], approved=True),
         **{'Host': 'dashboard.example', 'Origin': 'https://dashboard.example',
            'X-Forwarded-Proto': 'https', 'Authorization': auth.authorization(credentials)})
    saved = json.loads(next(approvals.directory(exp).glob('*.json')).read_bytes())
    assert saved['source']['generator_ref'] == 'source-gen' and saved['replies'] == ['draft']


def test_no_approval_for_fixed_failed_or_empty_cases(private_server):
    base, root, _ = private_server
    exp, run = _run(root, fixed=True, records=[ROW])
    assert not tokens(report._cases_html(run))
    with pytest.raises(HTTPError) as exc:
        post(base, dict(case_id='c-1', side='candidate', token='0'*64, approved=True))
    assert exc.value.code == 403 and not approvals.directory(exp).exists()
    for change in [dict(status='failed'), dict(status='pending'), dict(context=[]),
                   dict(baseline_replies=[], candidate_replies=[' '])]:
        _, run = _run(root, records=[dict(ROW, **change)])
        assert not tokens(report._cases_html(run))


@pytest.mark.skipif(os.getenv('DH_APPROVAL_BROWSER_TEST') != '1', reason='optional local browser test')
def test_mobile_tap_refresh_and_undo(private_server):
    from playwright.sync_api import sync_playwright
    base, root, _ = private_server
    _run(root, records=[ROW])
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        try:
            page = browser.new_page(viewport={'width': 390, 'height': 844}, has_touch=True)
            page.set_default_timeout(10000)
            page.goto(base + PAGE + '#case-c-1')
            page.wait_for_function("document.querySelector('[data-live-status]').textContent.startsWith('实时更新')")
            button = page.locator('[data-side=candidate]')
            assert button.bounding_box()['width'] >= 44 and button.bounding_box()['height'] >= 44
            button.tap()
            page.wait_for_selector('[data-side=candidate][aria-pressed=true]')
            assert page.locator('[data-side=baseline]').get_attribute('aria-pressed') == 'false'
            page.reload()
            page.wait_for_selector('[data-side=candidate][aria-pressed=true]')
            button.tap()
            page.wait_for_selector('[data-side=candidate][aria-pressed=false]')
            assert not list(root.glob('instances/demo/reply-approvals/*/*.json'))
        finally:
            browser.close()

@pytest.mark.parametrize('pilot', [False, True])
def test_share_is_limited_to_published_development_drafts(private_server, pilot):
    base, root, _ = private_server
    exp, _ = _run(root, records=[ROW])
    instance = exp.parent.parent
    spec = json.loads((exp / 'spec.json').read_bytes())
    if pilot:
        spec['id'] = 'pilot-example'
    with pytest.raises(ValueError):
        approvals.publish_page(instance, dict(spec, dataset='fixed_test'), {1: ROW}, pilot=pilot)
    page = approvals.publish_page(instance, spec, {1: ROW, 2: dict(ROW, status='failed')}, pilot=pilot)
    marks = page.pop('marks')
    assert set(marks) == {'1-baseline', '1-candidate'} and 'Want tea?' not in json.dumps(page)

    def send(data, **headers):
        fields = {'Content-Type': 'application/json', 'Origin': base, 'X-DH-Action': 'approve-reply',
                  'X-Forwarded-For': '127.0.0.1', **headers}
        with urlopen(Request(base + '/api/page-approvals', headers=fields, data=json.dumps(data).encode())) as r:
            return json.load(r) if r.status == 200 else r.status

    token = marks['1-candidate']
    choice = dict(page, token=token, approved=True)
    for patch, headers, code in [
        ({'key': ''}, {}, 403), ({'page': '0' * 64}, {}, 403), ({'token': '../bad'}, {}, 409),
        ({'replies': ['override']}, {}, 400), ({'approved': 'true'}, {}, 400),
        ({}, {'Origin': 'https://other.invalid'}, 403), ({}, {'X-DH-Action': ''}, 403),
    ]:
        with pytest.raises(HTTPError) as err:
            send({**choice, **patch}, **headers)
        assert err.value.code == code
    assert send(page) == []
    assert send(choice) == 204
    assert send(page) == [token]
    item = instance / approvals.DIRECTORY / spec['id'] / (token + '.json')
    saved = json.loads(item.read_bytes())
    assert saved['context'] == ROW['context'] and saved['replies'] == ROW['candidate_replies']
    assert 'human_reply' not in saved and saved['source']['side'] == 'candidate'
    ratings = dict(page, ratings=True)
    assert send(ratings) == {token: 'approved'}
    down = dict(page, token=token, rating='rejected')
    for bad in [dict(down, rating='wrong'), dict(down, rating=False), dict(down, approved=True),
                dict(down, replies=['override']), dict(page, ratings='true')]:
        with pytest.raises(HTTPError) as err:
            send(bad)
        assert err.value.code == 400
    assert send(down) == 204 and not item.exists()
    assert send(page) == [] and send(ratings) == {token: 'rejected'}
    rejected = item.parent / 'rejected' / item.name
    original = rejected.read_bytes()
    saved = json.loads(original)
    assert saved['label'] == 'owner_rejected' and saved['author'] == 'ai'
    assert 'rejected_at' in saved and 'approved_at' not in saved and 'human_reply' not in saved
    assert saved['replies'] == ROW['candidate_replies'] and saved['context'] == ROW['context']
    assert rejected.stat().st_mode & 0o077 == 0
    assert send(down) == 204 and rejected.read_bytes() == original
    assert send(dict(choice, approved=False)) == 204 and rejected.exists()
    assert send(dict(down, rating='approved')) == 204 and not rejected.exists() and item.exists()
    assert send(dict(choice, approved=False)) == 204 and not item.exists()
    assert send(down) == 204 and send(dict(down, rating='clear')) == 204
    assert send(ratings) == {} and not rejected.exists()
    if pilot:
        approvals.publish_page(instance, spec, {1: dict(ROW, candidate_replies=['updated'])}, pilot=True)
    else:
        _write(exp / 'cases.jsonl', json.dumps(dict(ROW, candidate_replies=['updated'])))
    with pytest.raises(HTTPError) as err:
        send(choice)
    assert err.value.code == 409 and send(page) == []
    with pytest.raises(HTTPError) as err:
        send(down)
    assert err.value.code == 409 and send(ratings) == {}

@pytest.mark.parametrize('pilot', [False, True])
def test_each_draft_is_bound_to_its_own_stage(private_server, pilot):
    _, root, _ = private_server
    exp, _ = _run(root, records=[ROW])
    spec = json.loads((exp / 'spec.json').read_bytes())
    if pilot:
        spec['id'] = 'pilot-stages'
    instances = root / 'instances'
    stages = {'initial': ['first'], 'edit-1': ['second'], 'edit-2': ROW['candidate_replies'], 'empty': []}
    def publish():
        return approvals.publish_page(exp.parent.parent, spec, {1: ROW}, stages={1: stages}, pilot=pilot)
    page = publish()
    marks = page.pop('marks')
    assert '1-empty' not in marks and marks['1-edit-2'] == marks['1-candidate']
    assert len(set(marks.values())) == 4 and 'first' not in json.dumps(page)
    def select(stage, approved=True):
        approvals.page_action(instances, dict(page, token=marks['1-'+stage], approved=approved))
    for name in ('initial', 'edit-1'):
        select(name)
        path = exp.parent.parent / approvals.DIRECTORY / spec['id'] / (marks['1-'+name]+'.json')
        saved = json.loads(path.read_bytes())
        assert saved['source']['stage'] == name and saved['replies'] == stages[name]
        assert saved['context'] == ROW['context'] and saved['author'] == 'ai'
        assert 'human_reply' not in saved
    select('edit-1',False)
    assert approvals.page_action(instances,page) == [marks['1-initial']]
    stages['edit-1'] = ['replacement']
    assert publish()['marks']['1-initial'] == marks['1-initial']
    with pytest.raises(LookupError):
        select('edit-1')
