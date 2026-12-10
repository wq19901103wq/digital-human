"""Factor observations preserve source binding, unknowns and within-unit links."""
import json

import pytest

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json, write_json
from src.judge.diagnostics import identity_inspection as inspection
from src.judge.features import ownership_semantic_factor_features as factors
from src.judge.features import ownership_semantic_fewshot_features as fewshot
from tests.judge.test_ownership_semantic_fewshot import (
    blind, materials, example_materials, observed,
)


def annotated(blind):
    value = observed(blind)
    for units in value.values():
        for unit in units:
            unit.update(source_status='committed' if unit['source_ref'] else 'unknown',
                reply_status='negotiating', predicate_relation='same_predicate',
                continuity_basis='response_chain', reference_mode='literal')
    return value


def shared(blind):
    return factors.shared_sources(annotated(blind))


class Client:
    def __init__(self, blind):
        self.blind, self.calls = blind, []

    def cache_identity(self):
        return dict(provider='test', model='test')

    def run(self, prompt, schema):
        self.calls.append((prompt, schema))
        with tracing.step('codex', dict(prompt=prompt)) as event:
            event['result'] = json.dumps(shared(self.blind))
            return event['result']


def test_old_observations_unchanged_and_raw_role_factors_encoded(blind):
    channel = factors.FactorChannel([(blind, annotated(blind))])
    value = channel.parse_response(json.dumps(shared(blind)), blind)
    left, right = channel.option_additions(value)
    old = fewshot.FewshotChannel.option_additions(value)
    assert left[:20].tolist() == old[0].tolist()
    assert right[:20].tolist() == old[1].tolist()
    assert len(left) == len(right) == len(channel.FEATURE_NAMES)
    assert len(set(channel.FEATURE_NAMES)) == len(channel.FEATURE_NAMES)
    vector = dict(zip(channel.FEATURE_NAMES, left))
    assert vector['ownership_factors.subject_different'] == 1
    assert vector['ownership_factors.subject_different|source_status=committed'] == 1
    assert vector['ownership_factors.target_different'] == 0  # unknown is not a mismatch
    assert not any(name in channel.FEATURE_NAMES for name in ('winner', 'probability', 'human_option'))


def test_crosses_preserve_unit_pairing_and_ignore_comparison_labels(blind):
    value = shared(blind)
    first = value['option_A'][0]
    first.update(predicate_relation='different_predicate', comparison='insufficient_evidence')
    second = dict(first, reply_subject='P2', predicate_relation='same_predicate')
    value['option_A'].append(second)
    parsed = factors.FactorChannel.parse_response(json.dumps(value), blind)
    vector = dict(zip(factors.FEATURE_NAMES, factors.FactorChannel.option_additions(parsed)[0]))
    assert vector['ownership_factors.subject_different|predicate_relation=same_predicate'] == 0
    assert vector['ownership_factors.subject_equal|predicate_relation=same_predicate'] == 1
    # No label-based correction: raw roles and comparison remain independent observations.
    assert vector['ownership_semantics.comparison=changed_subject'] == 0
    assert vector['ownership_factors.subject_different'] == 1


def test_reversed_roles_and_family_mapping_are_observations_not_verdicts(blind):
    value = shared(blind)
    source, reply = value['source_events'][0], value['option_A'][0]
    source.update(source_subject='P2', source_target='P1')
    reply.update(reply_subject='P1', reply_target='P2')
    vector = dict(zip(factors.FEATURE_NAMES, factors.FactorChannel.option_additions(value)[0]))
    assert vector['ownership_factors.roles_reversed'] == 1
    source.update(source_subject='P2的孩子', source_target='unknown')
    reply.update(reply_subject='P2的孩子', reply_target='unknown', reference_mode='family_metonymy')
    vector = dict(zip(factors.FEATURE_NAMES, factors.FactorChannel.option_additions(value)[0]))
    assert vector['ownership_factors.subject_equal'] == 1
    assert vector['ownership_factors.roles_reversed'] == 0
    assert vector['ownership_factors.reference_mode=family_metonymy'] == 1


@pytest.mark.parametrize('field,value', [
    ('source_status', 'made_up'), ('reply_status', True), ('predicate_relation', ''),
    ('continuity_basis', None), ('reference_mode', []),
    ('source_excerpt', 'fabricated'), ('source_index', True), ('winner', 'A'),
])
def test_new_contract_reuses_source_evidence_and_index_validation(blind, field, value):
    data = shared(blind)
    target = data['source_events'][0] if field in ('source_status', 'source_excerpt') else data['option_A'][0]
    target[field] = value
    with pytest.raises(ValueError):
        factors.FactorChannel.parse_response(json.dumps(data), blind)


def test_missing_factors_and_conflicting_shared_source_status_rejected(blind):
    with pytest.raises(ValueError, match='缺少'):
        factors.FactorChannel([(blind, observed(blind))])
    value = annotated(blind)
    value['option_B'] = [dict(value['option_A'][0], source_status='negotiating')]
    with pytest.raises(ValueError, match='不同事件状态'):
        factors.shared_sources(value)


def test_empty_units_produce_zero_vector(blind):
    data = dict(source_events=[], option_A=[], option_B=[])
    parsed = factors.FactorChannel.parse_response(json.dumps(data), blind)
    assert all(not vector.any() for vector in factors.FactorChannel.option_additions(parsed))


def test_multimessage_proposition_keeps_excerpt_bound_to_one_message(blind):
    blind['option_A'].append('后面再确认时间')
    data = shared(blind)
    unit = data['option_A'][0]
    unit['reply_proposition'] = '本人先问看房情况，之后再确认时间'
    unit['reply_excerpt'] = ' '.join(blind['option_A'])
    with pytest.raises(ValueError, match='候选原文非法'):
        factors.FactorChannel.parse_response(json.dumps(data), blind)
    unit['reply_excerpt'] = blind['option_A'][0]
    assert factors.FactorChannel.parse_response(json.dumps(data), blind) == data


def test_request_schema_has_unique_required_fields(blind):
    schema = factors.FactorChannel.response_schema(blind)
    for name in ('source_events', 'option_A', 'option_B'):
        item = schema['properties'][name]['items']
        assert len(item['required']) == len(set(item['required']))
        assert set(item['required']) == set(item['properties'])


def test_blind_source_bound_material_diagnostic_records_vectors_and_resumes(example_materials, blind):
    source, output, _, examples = example_materials
    document = read_json(examples)
    example = document['rows'][0]
    for units in example['features'].values():
        for unit in units:
            unit.update(source_status='committed' if unit['source_ref'] else 'unknown',
                reply_status='negotiating', predicate_relation='same_predicate',
                continuity_basis='response_chain', reference_mode='literal')
    write_json(examples, document)
    client = Client(blind)

    def run():
        return inspection.inspect_cases(None, [], 'j-saved', output, materials=source,
            feature_examples=examples, channel=factors.CHANNEL, workers=1, client=client)

    report = run()
    assert report['status'] == 'complete' and len(client.calls) == 2
    assert report['conditions']['channel']['feature_names'] == list(factors.FEATURE_NAMES)
    for entry in report['entries']:
        assert len(entry['feature_vectors']['option_A']) == len(factors.FEATURE_NAMES)
    for prompt, schema in client.calls:
        assert 'source_status' in prompt and 'source_status' in schema['properties']['source_events']['items']['properties']
        assert all(text not in prompt for text in ('human_option', 'case_id', 'confirmed_error',
                                                   'NEVER_PASS_REVIEW_LABELS_TO_MODEL'))
    assert run()['entries'] == report['entries'] and len(client.calls) == 2
    document['rows'][0]['features']['option_A'][0]['continuity_basis'] = 'unique_detail'
    write_json(examples, document)
    with pytest.raises(ConfigError, match='条件变化'):
        run()
    assert len(client.calls) == 2


def test_cli_routes_factor_channel_with_training_examples(monkeypatch, tmp_path):
    from scripts import evaluate_judge
    called = []
    monkeypatch.setattr(evaluate_judge, 'cmd_identity_features', lambda args: called.append(args))
    monkeypatch.setattr('sys.argv', ['evaluate_judge.py', 'identity-features', '--materials', 'm.json',
        '--judge', 'j-example', '--channel', factors.CHANNEL, '--feature-examples', 'e.json',
        '--output', str(tmp_path)])
    evaluate_judge.main()
    assert called[0].channel == factors.CHANNEL
