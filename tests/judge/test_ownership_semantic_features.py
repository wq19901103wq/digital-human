"""Contract and source isolation for event ownership diagnostics."""
import json
from copy import deepcopy

import pytest

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json, write_json
from src.judge.diagnostics import identity_inspection as inspection
from src.judge.features import ownership_semantic_features as semantic
from src.judge.features import ownership_semantic_parallel_features as parallel


@pytest.fixture
def blind():
    return dict(relationship='private', context_original=[
        '<speaker_roster>P1=本人；P2=朋友</speaker_roster>',
        '<messages_to_reply><message role="other">P2：我明天看房</message></messages_to_reply>'],
        option_A=['我明天看的房怎么样'], option_B=['也帮我找个房吧'])


def unit(blind, **changes):
    result = dict(reply_excerpt=blind['option_A'][0], act='question',
        event_relation='same_event', comparison='changed_subject',
        source_ref='context:1:0', source_excerpt='我明天看房', source_subject='P2',
        source_target='unknown', reply_subject='P1', reply_target='unknown',
        reason='将同一看房计划归给本人')
    return dict(result, **changes)


def observed(blind):
    return dict(option_A=[unit(blind)], option_B=[unit(blind,
        reply_excerpt=blind['option_B'][0], act='request', event_relation='new_related_event',
        comparison='compatible_new_content', source_ref='', source_excerpt='',
        reply_target='P2', reason='另起新的帮忙请求，没有接走原计划')])


def test_semantics_keeps_same_event_and_new_request_distinct(blind):
    parsed = semantic.parse_response(json.dumps(observed(blind)), blind)
    left, right = semantic.option_additions(parsed)
    assert len(left) == len(right) == len(semantic.FEATURE_NAMES) == 20
    changed = semantic.FEATURE_NAMES.index('ownership_semantics.comparison=changed_subject')
    compatible = semantic.FEATURE_NAMES.index('ownership_semantics.comparison=compatible_new_content')
    assert (left[changed], right[changed], left[compatible], right[compatible]) == (1, 0, 0, 1)


@pytest.mark.parametrize('changes', [
    {'source_excerpt': '不存在的原话'}, {'source_ref': 'context:9:0'},
    {'event_relation': 'new_related_event'}, {'source_ref': '', 'source_excerpt': ''},
    {'reply_excerpt': '另编候选'}, {'winner': 'A'},
])
def test_semantics_rejects_unbound_or_invalid_claims(blind, changes):
    value = observed(blind)
    value['option_A'][0].update(changes)
    with pytest.raises(ValueError):
        semantic.parse_response(json.dumps(value), blind)


def test_unknown_without_evidence_and_empty_observations_are_allowed(blind):
    value = dict(option_A=[unit(blind, comparison='insufficient_evidence',
        event_relation='unclear', source_ref='', source_excerpt='')], option_B=[])
    assert semantic.parse_response(json.dumps(value), blind) == value
    value['winner'] = 'A'
    with pytest.raises(ValueError):
        semantic.parse_response(json.dumps(value), blind)


@pytest.fixture
def materials(tmp_path, monkeypatch, blind):
    root = tmp_path / 'instance'
    monkeypatch.setattr(inspection.versions, 'PRIVATE', root)
    training = root / 'judge_training' / 'saved' / 'training.json'
    rows, reviews = [], []
    for case_id, category, focus in (('error', 'confirmed_error', 'A'),
                                     ('normal', 'protected_response', 'B')):
        rows.append(dict(case_id=case_id, split='train', blind=deepcopy(blind), human_option='A'))
        reviews.append(dict(case_id=case_id, source=dict(source_path=str(training)),
            context=blind['context_original'], A=blind['option_A'], B=blind['option_B'],
            focus_option=focus, category=category, decision=dict(retained=True),
            annotation_only='NEVER_PASS_REVIEW_LABELS_TO_MODEL'))
    write_json(training, dict(rows=rows))
    source = root / 'analysis' / 'reviews.json'
    write_json(source, dict(schema='ownership-retained-materials-v1',
        kind='review_annotations_only', rows=reviews))
    judge = root / 'judges' / 'j-saved'
    config = dict(feature_llm=dict(provider='test', model='test'))
    write_json(judge / 'config.json', config)
    monkeypatch.setattr(inspection.versions, 'judge_dir', lambda ref: dict(dir=str(judge), config=config))
    return source, root / 'analysis' / 'diagnostic', training


class SemanticClient:
    def __init__(self, blind):
        self.blind, self.prompts = blind, []

    def cache_identity(self):
        return dict(provider='test', model='test')

    def run(self, prompt, schema):
        self.prompts.append(prompt)
        with tracing.step('codex', dict(prompt=prompt)) as event:
            event['result'] = json.dumps(observed(self.blind))
            return event['result']


@pytest.mark.parametrize('channel', [semantic, parallel])
def test_material_diagnostic_is_blind_resumable_and_not_final_scoring(materials, blind, channel):
    source, output, _ = materials
    client = SemanticClient(blind)
    def run():
        return inspection.inspect_cases(None, [], 'j-saved', output, materials=source,
            channel=channel.CHANNEL, workers=1, client=client)
    report = run()
    assert report['status'] == 'complete'
    assert len(client.prompts) == 2
    assert all('NEVER_PASS_REVIEW_LABELS_TO_MODEL' not in prompt and 'human_option' not in prompt
               and 'confirmed_error' not in prompt for prompt in client.prompts)
    assert all(entry['input'] == channel.build_input(blind) for entry in report['entries'])
    assert all(entry['option_origins'] == dict(human_option='A', candidate_option='B')
               for entry in report['entries'])
    summary = report['material_summary']
    assert (summary['detected_errors'], summary['false_alarms'], summary['incomplete']) == (1, 0, 0)
    assert summary['ready_for_training_test'] and not summary['final_miss_rate_evaluated']
    assert read_json(output / 'material-summary.json') == summary
    assert '不代表最终漏判改善' in (output / 'report.md').read_text()
    assert run()['material_summary'] == summary
    assert len(client.prompts) == 2


@pytest.mark.parametrize('change', ['reply', 'split', 'retained'])
def test_material_diagnostic_refuses_changed_or_nontraining_review(materials, blind, change):
    source, output, training = materials
    if change == 'retained':
        document = read_json(source)
        document['rows'][0]['decision']['retained'] = False
        write_json(source, document)
    else:
        document = read_json(training)
        if change == 'reply':
            document['rows'][0]['blind']['option_A'] = ['被改写']
        else:
            document['rows'][0]['split'] = 'test'
        write_json(training, document)
    client = SemanticClient(blind)
    with pytest.raises(ConfigError):
        inspection.inspect_cases(None, [], 'j-saved', output, materials=source,
            channel=semantic.CHANNEL, client=client)
    assert not client.prompts


@pytest.mark.parametrize('kwargs', [dict(experiment='experiment'), dict(case_ids=['error']),
    dict(branch='baseline'), dict(round_index=1), dict(channel='identity_joint_v2')])
def test_material_source_cannot_mix_experiment_controls(materials, blind, kwargs):
    source, output, _ = materials
    args = dict(experiment=None, case_ids=[], channel=semantic.CHANNEL,
                materials=source, judge_ref='j-saved', output=output, client=SemanticClient(blind))
    args.update(kwargs)
    with pytest.raises((ValueError, ConfigError)):
        inspection.inspect_cases(**args)


@pytest.mark.parametrize('complete, false_alarm', [(False, False), (True, True)])
def test_incomplete_or_false_alarm_cannot_pass_diagnostic(blind, complete, false_alarm):
    entries = [dict(case_id='error', status='ok' if complete else 'incomplete',
                    **(dict(parsed=observed(blind)) if complete else {})),
               dict(case_id='normal', status='ok', parsed=observed(blind))]
    reviews = dict(error=dict(focus_option='A', category='confirmed_error'),
        normal=dict(focus_option='A' if false_alarm else 'B', category='protected_response'))
    assert not inspection.material_summary(entries, reviews)['ready_for_training_test']


@pytest.mark.parametrize('extra, expected', [([], semantic.CHANNEL),
    (['--channel', parallel.CHANNEL], parallel.CHANNEL)])
def test_material_cli_selects_semantic_channel(monkeypatch, tmp_path, extra, expected):
    from scripts import evaluate_judge
    called = []
    monkeypatch.setattr(evaluate_judge, 'cmd_identity_features', lambda args: called.append(args))
    monkeypatch.setattr('sys.argv', ['evaluate_judge.py', 'identity-features', '--materials',
        'review.json', '--judge', 'j-saved', '--output', str(tmp_path / 'out'), *extra])
    evaluate_judge.main()
    assert len(called) == 1
    assert called[0].channel == expected and called[0].experiment is None


@pytest.mark.parametrize('extra', [
    ['--case', 'example'], ['--branch', 'baseline'], ['--round', '1'],
    ['--channel', 'identity_joint_v2'], ['--experiment', 'experiment'],
])
def test_material_cli_rejects_conflicting_controls(monkeypatch, tmp_path, extra):
    from scripts import evaluate_judge
    called = []
    monkeypatch.setattr(evaluate_judge, 'cmd_identity_features', lambda args: called.append(args))
    monkeypatch.setattr('sys.argv', ['evaluate_judge.py', 'identity-features', '--materials',
        'review.json', '--judge', 'j-saved', '--output', str(tmp_path / 'out'), *extra])
    with pytest.raises(SystemExit) as exc:
        evaluate_judge.main()
    assert exc.value.code == 2 and not called


def test_parallel_channel_binds_base_and_uses_separate_blind_prompt(blind):
    assert parallel.build_input(blind) == dict(semantic.build_input(blind), channel=parallel.CHANNEL)
    document = parallel.channel_document()
    assert document['base_channel'] == semantic.channel_document()
    assert document['code_sha256'] != document['base_channel']['code_sha256']
    assert document['decision_policy'] == 'observations_only'
    assert parallel.prompt_for(blind) != semantic.prompt_for(blind)
    assert '{{case}}' not in parallel.prompt_for(blind)
    assert json.loads(parallel.prompt_for(blind).split('输入：')[-1]) == parallel.build_input(blind)


@pytest.mark.parametrize('channel', [semantic, parallel])
def test_experiment_cli_refuses_material_only_channels(monkeypatch, tmp_path, channel):
    from scripts import evaluate_judge
    called = []
    monkeypatch.setattr(evaluate_judge, 'cmd_identity_features', lambda args: called.append(args))
    monkeypatch.setattr('sys.argv', ['evaluate_judge.py', 'identity-features', '--experiment',
        'experiment', '--case', 'example', '--judge', 'j-saved', '--channel', channel.CHANNEL,
        '--output', str(tmp_path / 'out')])
    with pytest.raises(SystemExit) as exc:
        evaluate_judge.main()
    assert exc.value.code == 2 and not called
