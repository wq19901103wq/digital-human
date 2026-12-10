"""Training examples stay blind, source-bound and separate from diagnostics."""
import json
from copy import deepcopy

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure import tracing
from src.infrastructure.storage import read_json, write_json
from src.judge.diagnostics import identity_inspection as inspection
from src.judge.features import ownership_semantic_fewshot_features as fewshot
from src.judge.features import ownership_semantic_parallel_features as parallel
from tests.judge.test_ownership_semantic_features import (
    blind, materials, observed as base_observed, SemanticClient as BaseSemanticClient,
)


def observed(blind):
    features = base_observed(blind)
    for units in features.values():
        for unit in units:
            unit['reply_proposition'] = unit['reply_subject'] + '：' + unit['reply_excerpt']
            unit['source_proposition'] = ('P2计划明天看房' if unit['source_ref'] else '')
    return features


class SemanticClient(BaseSemanticClient):
    def run(self, prompt, schema):
        self.prompts.append(prompt)
        with tracing.step('codex', dict(prompt=prompt)) as event:
            event['result'] = json.dumps(fewshot.shared_sources(observed(self.blind)))
            return event['result']


@pytest.fixture
def example_materials(materials, blind):
    source, output, training = materials
    document = read_json(training)
    for row in document['rows']:
        row['source_chat_id'] = 'diagnostic-chat'
    example = deepcopy(blind)
    for key in ('context_original', 'option_A', 'option_B'):
        example[key] = [text.replace('房', '车') for text in example[key]]
    document['rows'].append(dict(case_id='example', split='train', blind=example,
                                human_option='B', source_chat_id='example-chat'))
    write_json(training, document)
    review = deepcopy(read_json(source)['rows'][0])
    features = observed(example)
    for units in features.values():
        for unit in units:
            unit['source_excerpt'] = unit['source_excerpt'].replace('房', '车')
            unit['source_proposition'] = unit['source_proposition'].replace('房', '车')
    review.update(case_id='example', context=example['context_original'],
                  A=example['option_A'], B=example['option_B'], features=features)
    examples = source.with_name('examples.json')
    write_json(examples, dict(schema='ownership-retained-materials-v1',
                             kind='review_annotations_only', rows=[review]))
    return source, output, training, examples


def inspect(paths, client):
    source, output, _, examples = paths
    return inspection.inspect_cases(None, [], 'j-saved', output, materials=source,
        feature_examples=examples, channel=fewshot.CHANNEL, workers=1, client=client)


def test_fewshot_only_adds_blind_input_output_examples_and_resumes(example_materials, blind):
    client = SemanticClient(blind)
    report = inspect(example_materials, client)
    assert report['status'] == 'complete' and len(client.prompts) == 2
    for prompt in client.prompts:
        assert '我明天看车' in prompt and 'changed_subject' in prompt
        assert all(text not in prompt for text in (
            'human_option', 'confirmed_error', 'NEVER_PASS_REVIEW_LABELS_TO_MODEL',
            '"case_id"', '"focus_option"', '"decision"'))
    document = report['conditions']['channel']
    assert document['base_channel'] == parallel.channel_document()
    assert document['feature_names'] == list(parallel.FEATURE_NAMES)
    assert inspect(example_materials, client)['material_summary'] == report['material_summary']
    assert len(client.prompts) == 2
    # Both source documents and their shared training file are bound once at entry.
    assert len(report['conditions']['review_inputs']) == 3


@pytest.mark.parametrize('change', [
    'case', 'chat', 'question', 'missing_chat', 'split', 'reply', 'feature', 'retained',
])
def test_examples_cannot_overlap_or_escape_training_binding(example_materials, blind, change):
    source, _, training, examples = example_materials
    document, reviews = read_json(training), read_json(examples)
    row, review = document['rows'][-1], reviews['rows'][0]
    if change == 'case':
        row['case_id'] = review['case_id'] = 'error'
    elif change == 'chat':
        row['source_chat_id'] = 'diagnostic-chat'
    elif change == 'question':
        row['blind']['context_original'] = review['context'] = blind['context_original']
    elif change == 'missing_chat':
        del row['source_chat_id']
    elif change == 'split':
        row['split'] = 'validation'
    elif change == 'reply':
        review['A'] = ['改写后的回复']
    elif change == 'feature':
        review['features']['option_A'][0]['source_excerpt'] = '没有这条证据'
    else:
        review['decision']['retained'] = False
    write_json(training, document)
    write_json(examples, reviews)
    client = SemanticClient(blind)
    with pytest.raises((ConfigError, ValueError)):
        inspect(example_materials, client)
    assert not client.prompts


def test_changed_example_features_cannot_reuse_previous_success(example_materials, blind):
    client = SemanticClient(blind)
    inspect(example_materials, client)
    examples = example_materials[-1]
    document = read_json(examples)
    document['rows'][0]['features']['option_A'][0]['reason'] = '补充的事件判断依据'
    write_json(examples, document)
    with pytest.raises(ConfigError, match='条件变化'):
        inspect(example_materials, client)
    assert len(client.prompts) == 2


def test_example_and_query_bind_each_message_speaker_without_rewriting_text(blind):
    original = deepcopy(blind)
    example = deepcopy(blind)
    example['option_A'] = ['你明天去看房吗？', '我想问的是“你去不去”\n不是说我去']
    channel = fewshot.FewshotChannel([(example, observed(example))])
    query = json.loads(channel.prompt_for(blind).rsplit('\n输入：', 1)[1])
    for value, source in ((query, blind), (channel.examples[0]['input'], example)):
        for option in ('option_A', 'option_B'):
            assert value[option]['speaker'] == 'P1'
            assert [message['speaker'] for message in value[option]['messages']] == [
                'P1'] * len(source[option])
            assert [message['text'] for message in value[option]['messages']] == source[option]
    assert blind == original
    schema = channel.response_schema(blind)
    assert list(schema['properties']) == ['source_events', 'option_A', 'option_B']
    fields = list(schema['properties']['option_A']['items']['properties'])
    example_unit = channel.examples[0]['output']['option_A'][0]
    assert list(example_unit) == fields
    assert fields.index('reply_proposition') < fields.index('comparison')
    assert fields.index('source_index') < fields.index('comparison')
    assert fields.index('reply_subject') < fields.index('comparison')
    assert channel.FEATURE_NAMES == parallel.FEATURE_NAMES


def test_propositions_are_saved_without_changing_gbdt_encoding(blind):
    channel = fewshot.FewshotChannel([(blind, observed(blind))])
    shared = fewshot.shared_sources(observed(blind))
    parsed = channel.parse_response(json.dumps(shared), blind)
    assert parsed == shared
    assert channel.parse_response(json.dumps(parsed), blind) == parsed
    for actual, expected in zip(channel.option_additions(parsed),
                                parallel.option_additions(base_observed(blind))):
        assert actual.tolist() == expected.tolist()
    assert parsed['option_B'][0]['source_index'] == -1


@pytest.mark.parametrize('field,value', [
    ('reply_proposition', None), ('reply_proposition', ''),
    ('source_proposition', 3), ('source_proposition', ''),
    ('source_excerpt', '不存在的证据'), ('event_relation', 'new_related_event'),
    ('winner', 'A'),
])
def test_propositions_reuse_parent_evidence_and_event_validation(blind, field, value):
    features = fewshot.shared_sources(observed(blind))
    target = features['source_events'][0] if field in fewshot.SOURCE_FIELDS else features['option_A'][0]
    target[field] = value
    with pytest.raises(ValueError):
        fewshot.FewshotChannel.parse_response(json.dumps(features), blind)


def test_missing_proposition_and_unsourced_table_entry_are_rejected(blind):
    features = fewshot.shared_sources(observed(blind))
    del features['option_A'][0]['reply_proposition']
    with pytest.raises(ValueError):
        fewshot.FewshotChannel.parse_response(json.dumps(features), blind)
    features = fewshot.shared_sources(observed(blind))
    features['source_events'][0]['source_ref'] = ''
    with pytest.raises(ValueError):
        fewshot.FewshotChannel.parse_response(json.dumps(features), blind)


def test_both_options_share_one_source_without_changing_feature_encoding(blind):
    expanded = observed(blind)
    expanded['option_B'][0] = dict(expanded['option_A'][0],
        reply_excerpt=blind['option_B'][0], reply_proposition='P1问P2明天是否看房',
        act='question', comparison='same_ownership')
    shared = fewshot.shared_sources(expanded)
    parsed = fewshot.FewshotChannel.parse_response(json.dumps(shared), blind)
    assert len(parsed['source_events']) == 1
    assert parsed['option_A'][0]['source_index'] == parsed['option_B'][0]['source_index'] == 0
    for actual, expected in zip(fewshot.FewshotChannel.option_additions(parsed),
                                parallel.option_additions(expanded)):
        assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize('index', [-2, 1, True, '0'])
def test_invalid_shared_source_index_is_rejected(blind, index):
    features = fewshot.shared_sources(observed(blind))
    features['option_A'][0]['source_index'] = index
    with pytest.raises(ValueError, match='索引'):
        fewshot.FewshotChannel.parse_response(json.dumps(features), blind)


def test_unused_source_cannot_bypass_parent_evidence_validation(blind):
    features = fewshot.shared_sources(observed(blind))
    features['source_events'].append(dict(features['source_events'][0], source_excerpt='捏造原文'))
    with pytest.raises(ValueError, match='未引用'):
        fewshot.FewshotChannel.parse_response(json.dumps(features), blind)


def test_new_content_without_source_cannot_claim_ownership_transfer(blind):
    features = fewshot.shared_sources(observed(blind))
    features['option_B'][0]['comparison'] = 'changed_subject'
    features['option_B'][0]['event_relation'] = 'same_event'
    with pytest.raises(ValueError, match='题内原文证据'):
        fewshot.FewshotChannel.parse_response(json.dumps(features), blind)


def test_prompt_does_not_substitute_placeholder_inside_example(blind):
    example = deepcopy(blind)
    example['option_A'] = ['我明天看的房怎么样{{case}}']
    channel = fewshot.FewshotChannel([(example, observed(example))])
    assert '{{case}}' in channel.prompt_for(blind)


@pytest.mark.parametrize('extra,valid', [
    (['--channel', fewshot.CHANNEL, '--feature-examples', 'examples.json'], True),
    (['--channel', fewshot.CHANNEL], False),
    (['--feature-examples', 'examples.json'], False),
    (['--channel', parallel.CHANNEL, '--feature-examples', 'examples.json'], False),
])
def test_cli_requires_paired_examples_and_channel(monkeypatch, tmp_path, extra, valid):
    from scripts import evaluate_judge
    called = []
    monkeypatch.setattr(evaluate_judge, 'cmd_identity_features', lambda args: called.append(args))
    monkeypatch.setattr('sys.argv', ['evaluate_judge.py', 'identity-features', '--materials',
        'review.json', '--judge', 'j-saved', '--output', str(tmp_path / 'out'), *extra])
    if valid:
        evaluate_judge.main()
        assert called[0].feature_examples.name == 'examples.json'
    else:
        with pytest.raises(SystemExit) as exc:
            evaluate_judge.main()
        assert exc.value.code == 2 and not called


def test_cli_cannot_mix_fewshot_with_experiment(monkeypatch, tmp_path):
    from scripts import evaluate_judge
    called = []
    monkeypatch.setattr(evaluate_judge, 'cmd_identity_features', lambda args: called.append(args))
    monkeypatch.setattr('sys.argv', ['evaluate_judge.py', 'identity-features', '--experiment',
        'experiment', '--case', 'case', '--judge', 'j-saved', '--output', str(tmp_path / 'out'),
        '--channel', fewshot.CHANNEL, '--feature-examples', 'examples.json'])
    with pytest.raises(SystemExit) as exc:
        evaluate_judge.main()
    assert exc.value.code == 2 and not called
