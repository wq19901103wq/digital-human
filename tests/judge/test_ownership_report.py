from copy import deepcopy
import json

import pytest

from src.judge.diagnostics.ownership_report import build_report
from src.judge.features import background_features
from src.judge.features import context_attribution
from src.judge.scoring import ownership
from tests.judge.test_judge_background_features import response


def observation(human, base, final, a=False, b=False, round_index=0):
    return dict(kind='judge', branch='candidate', round=round_index, status='ok',
                result={'identified_ai': ('A' if final >= .5 else 'B') == human}, events=[
                    {'kind': 'blind_mapping', 'data': {'human_option': human}},
                    {'kind': 'ownership_features', 'data': {'decision': {
                        'policy': 'test', 'base_probability_a': base, 'probability_a': final,
                        'triggered': a != b, 'flags': {
                            'option_A': [{}] if a else [], 'option_B': [{}] if b else []}}}}])


def save_case(path, cid, ref, operations, baseline, candidate):
    (path / 'traces' / (ref + '.json')).write_text(json.dumps(dict(
        case_id=cid, status='ok', operations=operations)))
    return dict(case_id=cid, status='ok', baseline_correct=baseline,
                candidate_correct=candidate, trace_ref=ref)


@pytest.mark.parametrize('family', ['ownership_features', 'contribution_features'])
def test_report_separates_rounds_human_flags_and_actual_harm(tmp_path, family):
    (tmp_path / 'traces').mkdir()
    (tmp_path / 'spec.json').write_text('{"kind":"judge_eval"}')
    rows = [dict(case_id='help', status='failed')]
    rows.append(save_case(tmp_path, 'help', 'a' * 32,
        [observation('B', .8, 0, a=True), observation('A', .8, .8, round_index=1)], False, True))
    rows.append(save_case(tmp_path, 'harm', 'b' * 32,
        [observation('A', .5, 0, a=True)], True, False))
    rows.append(save_case(tmp_path, 'dual', 'c' * 32,
        [observation('B', .2, .2, a=True, b=True)], True, True))
    rows.append(dict(case_id='missing', status='ok', baseline_correct=True,
                     candidate_correct=True, trace_ref='d' * 32))
    rows.append(dict(case_id='still_failed', status='failed'))
    (tmp_path / 'cases.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    for path in (tmp_path / 'traces').glob('*.json'):
        path.write_text(path.read_text().replace('ownership_features', family))
    report = build_report(tmp_path, family)
    assert report['retries'] == 1
    assert report['successful_cases'] == 4
    assert report['main']['observed'] == 3 and report['main']['missing'] == 1
    counts = report['main']['counts']
    assert counts['human_flagged'] == counts['generated_flagged'] == 2
    assert counts['both_flagged'] == counts['helped'] == counts['harmed'] == 1
    assert report['main']['net_corrected'] == 0
    assert report['supplemental']['observed'] == 1
    assert report['paired_first_round']['wins'] == report['paired_first_round']['losses'] == 1
    assert len(report['evidence_gaps']) == 1


def test_missing_or_inconsistent_evidence_is_not_counted_as_no_flags(tmp_path):
    (tmp_path / 'traces').mkdir()
    (tmp_path / 'spec.json').write_text('{"kind":"judge_eval"}')
    op = observation('A', .8, .8)
    op['result']['identified_ai'] = False
    row = save_case(tmp_path, 'bad', 'e' * 32, [op], True, True)
    (tmp_path / 'cases.jsonl').write_text(json.dumps(row))
    report = build_report(tmp_path)
    assert report['main']['observed'] == 0
    assert report['main']['rates']['human_flagged'] is None
    assert report['evidence_gaps'][0]['case_id'] == 'bad'


def test_feature_breakdown_deduplicates_flags_and_does_not_double_count_overall_help(tmp_path):
    (tmp_path / 'traces').mkdir()
    (tmp_path / 'spec.json').write_text('{"kind":"judge_eval"}')
    op = observation('B', .8, 0, a=True)
    event = op['events'][1]
    event['kind'] = 'contribution_features'
    event['data']['decision']['flags']['option_A'] = [
        {'feature': 'place_event_binding'}, {'feature': 'place_event_binding'},
        {'feature': 'reply_target_alignment'}]
    row = save_case(tmp_path, 'help', 'f' * 32, [op], False, True)
    (tmp_path / 'cases.jsonl').write_text(json.dumps(row))
    report = build_report(tmp_path, 'contribution_features')
    assert report['main']['counts']['helped'] == 1
    for feature in ('place_event_binding', 'reply_target_alignment'):
        assert report['main']['feature_breakdown'][feature] == dict(
            human_flagged=0, generated_flagged=1, helped_when_present=1, harmed_when_present=0)


def verified_observation(status, with_background=False, output_variant=None, semantic_variant=False,
                         *, blind=None, base=.8):
    blind = blind or {'relationship': 'group', 'option_A': ['我去过'], 'option_B': ['你去过吗'],
             'context_original': ['<context><message role="other">我去过</message></context>']}
    if with_background:
        blind['background'] = dict(lookup_mode='judge_self_wiki_v1',
            self_identity=dict(speaker_id='P1', role='self', name='阿禾', account='self',
                               person_id='self-id'),
            identities=[dict(id='self-id', name='阿禾')],
            facts=[dict(ref='self-work', subject_id='self-id', value='示例职业')])
    payload = background_features.build_input(blind, blind.get('background',
        {'identities': [], 'facts': []}))
    proposed = response()
    other = next(row['ref'] for row in payload['context'] if row['role'] == 'other')
    proposed['option_A']['attribution_checks'] = [dict(claim=blind['option_A'][0],
        claim_mode='self_continuation', context_owner='other', context_refs=[other],
        alignment='owner_shift', reason='接续了其他人的经历')]
    attribution = {'context_attribution': []}
    verified = deepcopy(proposed)
    if status == 'rejected':
        verified['option_A']['attribution_checks'][0]['claim_mode'] = 'quotation'
    if status == 'not_required':
        proposed['option_A']['attribution_checks'] = []
        attribution = verified = None
    final, decision = ownership.decide_verified(base, proposed, verified, payload)
    op = observation('A', base, final)
    op['events'][0]['data']['blind_case'] = blind
    client = dict(ownership_policy=ownership.VERIFIED_POLICY, ownership_stage='proposal',
                  ownership_adapter='a' * 64)
    context_client = dict(client)
    if output_variant is not None:
        client.update(ownership_output='compact_reasons_v1', ownership_output_adapter='b' * 64)
    if output_variant == 'shared_evidence_refs_v1':
        client.update(ownership_schema=output_variant, ownership_schema_adapter='c' * 64)
    if semantic_variant:
        client.update(ownership_semantics=(semantic_variant if isinstance(semantic_variant, str)
                                          else 'personal_claim_boundary_v1'),
                      ownership_semantics_adapter='d' * 64)
        if semantic_variant == 'dialogue_claim_boundary_v1':
            client['ownership_semantics_base_adapter'] = 'f' * 64
        if semantic_variant == 'context_claim_boundary_v1':
            client['ownership_semantics_prompt_adapters'] = {
                'personal': 'f' * 64, 'dialogue': 'e' * 64}
    stages = [('proposal', background_features.VERSION, payload, proposed)]
    if attribution is not None:
        stages.extend([
            ('context', context_attribution.VERSION, context_attribution.build_input(payload), attribution),
            ('reply_verification', context_attribution.VERSION,
             {**payload, 'extraction_protocol': context_attribution.VERSION,
              'context_attribution': []}, verified)])
    op['events'][1]['data'] = dict(input=payload, parsed=proposed,
        context_attribution=attribution, verified=verified, client=client, decision=decision)
    op['events'].extend(dict(kind='ownership_stage', status='ok',
        request=dict(policy=ownership.VERIFIED_POLICY, stage=stage, protocol=protocol,
                     input=stage_input, client={
                         **(context_client if stage == 'context' else client),
                         'ownership_stage': stage}),
        response={'parsed': parsed}) for stage, protocol, stage_input, parsed in stages)
    return op


@pytest.mark.parametrize('semantic_variant', [
    False, True, 'dialogue_claim_boundary_v1', 'context_claim_boundary_v1'])
@pytest.mark.parametrize('status', ['confirmed', 'rejected', 'not_required'])
@pytest.mark.parametrize('with_background', [False, True])
@pytest.mark.parametrize('output_variant', [None, 'compact_reasons_v1', 'shared_evidence_refs_v1'])
def test_verified_report_recomputes_decision_and_counts_retracted_proposals(
        tmp_path, status, with_background, output_variant, semantic_variant):
    (tmp_path / 'traces').mkdir()
    (tmp_path / 'spec.json').write_text('{"kind":"judge_eval"}')
    op = verified_observation(status, with_background, output_variant, semantic_variant)
    row = save_case(tmp_path, status, 'a' * 32, [op], True, status != 'confirmed')
    (tmp_path / 'cases.jsonl').write_text(json.dumps(row))
    report = build_report(tmp_path)
    assert report['main']['observed'] == 1 and report['main']['missing'] == 0
    summary = report['main']['verification']
    assert summary[status] == 1 and summary['observed'] == 1
    assert summary['proposal_triggered'] == (status != 'not_required')
    assert report['main']['counts']['harmed'] == (status == 'confirmed')
    assert len(report['flagged_or_overridden_cases']) == (status != 'not_required')
    assert report['failed_cases'] == 0
    assert report['evidence_gaps'] == []


@pytest.mark.parametrize('corruption', [
    'decision', 'blind_case', 'stage_input', 'stage_response', 'stage_client',
    'stage_missing', 'invalid_parsed', 'extra_stage', 'context_attribution',
    'background_input', 'background_blind_case', 'background_stage_input',
    'context_stage_output', 'context_stage_model', 'context_stage_adapter',
    'verification_stage_output',
    'context_stage_semantics', 'verification_stage_semantics',
    'verification_stage_semantics_adapter', 'verification_stage_semantics_base_adapter',
    'context_stage_prompt_adapters', 'verification_stage_prompt_adapters',
])
@pytest.mark.parametrize('semantic_variant', [
    True, 'dialogue_claim_boundary_v1', 'context_claim_boundary_v1'])
def test_verified_report_rejects_inconsistent_or_missing_stage_evidence(tmp_path, corruption, semantic_variant):
    (tmp_path / 'traces').mkdir()
    (tmp_path / 'spec.json').write_text('{"kind":"judge_eval"}')
    op = deepcopy(verified_observation('rejected', with_background=True,
                                     output_variant='shared_evidence_refs_v1', semantic_variant=semantic_variant))
    data = op['events'][1]['data']
    if corruption == 'decision':
        data['decision']['verification_status'] = 'confirmed'
    elif corruption == 'blind_case':
        op['events'][0]['data']['blind_case']['option_A'] = ['different']
    elif corruption == 'stage_input':
        op['events'][3]['request']['input']['option_A'] = ['SECRET_REPLY']
    elif corruption == 'stage_response':
        op['events'][3]['response']['parsed'] = {'context_attribution': [{}]}
    elif corruption == 'stage_client':
        op['events'][3]['request']['client']['ownership_stage'] = 'proposal'
    elif corruption == 'context_stage_output':
        op['events'][3]['request']['client']['ownership_output'] = 'compact_reasons_v1'
    elif corruption == 'context_stage_model':
        op['events'][3]['request']['client']['model'] = 'different'
    elif corruption == 'context_stage_adapter':
        op['events'][3]['request']['client']['ownership_adapter'] = 'd' * 64
    elif corruption == 'verification_stage_output':
        op['events'][4]['request']['client'].pop('ownership_output')
    elif corruption == 'context_stage_semantics':
        op['events'][3]['request']['client']['ownership_semantics'] = 'personal_claim_boundary_v1'
    elif corruption == 'verification_stage_semantics':
        op['events'][4]['request']['client'].pop('ownership_semantics')
    elif corruption == 'verification_stage_semantics_adapter':
        op['events'][4]['request']['client']['ownership_semantics_adapter'] = 'e' * 64
    elif corruption == 'verification_stage_semantics_base_adapter':
        op['events'][4]['request']['client']['ownership_semantics_base_adapter'] = 'e' * 64
    elif corruption == 'context_stage_prompt_adapters':
        op['events'][3]['request']['client']['ownership_semantics_prompt_adapters'] = {
            'personal': 'f' * 64, 'dialogue': 'e' * 64}
    elif corruption == 'verification_stage_prompt_adapters':
        op['events'][4]['request']['client']['ownership_semantics_prompt_adapters'] = {
            'personal': 'f' * 64, 'dialogue': 'a' * 64}
    elif corruption == 'stage_missing':
        op['events'].pop()
    elif corruption == 'invalid_parsed':
        data['parsed']['option_A']['attribution_checks'][0]['context_refs'] = ['absent']
    elif corruption == 'extra_stage':
        op['events'].append(deepcopy(op['events'][-1]))
    elif corruption == 'background_input':
        data['input'] = {**data['input'], 'background': {'identities': [], 'facts': []}}
    elif corruption == 'background_blind_case':
        op['events'][0]['data']['blind_case']['background'] = {'identities': [], 'facts': []}
    elif corruption == 'background_stage_input':
        op['events'][2]['request']['input'] = {
            **data['input'], 'background': {'identities': [], 'facts': []}}
    else:
        data['verified']['context_attribution'] = [{}]
    row = save_case(tmp_path, corruption, 'b' * 32, [op], True, True)
    (tmp_path / 'cases.jsonl').write_text(json.dumps(row))
    report = build_report(tmp_path)
    assert report['main']['observed'] == 0 and report['main']['missing'] == 1
    assert report['main']['verification']['observed'] == 0
    assert len(report['evidence_gaps']) == 1
