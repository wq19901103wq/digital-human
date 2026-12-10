"""Read-only paired diagnostics of saved joint identity-feature decisions."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.storage import read_json, write_json
from src.iteration.protocol import summarize_final_records
from src.judge.features import identity_refined_features as joint
from src.judge.features import identity_background_features
from src.judge.features import identity_group_features
from src.judge.features import identity_ownership_features
from src.judge.features import response_role_features as role
from src.judge.features import utterance_attribution_features as utterance
from src.judge.features import wiki_conflict_features as wiki
from src.judge.features import wiki_search_features as search
from src.judge.gbdt import GBDTScorer
from src.judge.scoring import identity_channels


COHORTS = ('regressed', 'improved', 'both_correct', 'both_wrong')
ADVERSE = {'experience_owner': {'other_borrowed'}, 'commitment_owner': {'other_borrowed'},
           'response_role': {'shifted'}, 'self_stance': {'contradicted', 'scope_changed'},
           'self_fact': {'contradicted', 'attribute_changed', 'time_changed'}}


def _channel(name):
    if name not in (joint.CHANNEL, identity_background_features.CHANNEL,
                    identity_group_features.CHANNEL, identity_ownership_features.CHANNEL,
                    role.CHANNEL, utterance.CHANNEL, wiki.CHANNEL, search.CHANNEL):
        raise ValueError('candidate is not a supported joint identity channel')
    return identity_channels.resolve(name)


def _unique(values, description):
    distinct = {json.dumps(value, sort_keys=True, ensure_ascii=False): value for value in values}
    if len(distinct) != 1:
        raise ValueError(description + ' missing/ambiguous')
    return next(iter(distinct.values()))


def _decision(trace, record, branch):
    operation = _unique([op for op in trace.get('operations', [])
        if op.get('kind') == 'judge' and op.get('branch') == branch
        and op.get('round') == 0 and op.get('status') == 'ok'], branch + ' round zero')
    events = operation.get('events', [])
    mapping = _unique([event['data'] for event in events
                       if event.get('kind') == 'blind_mapping'], 'blind mapping')
    human = mapping.get('human_option')
    if human not in ('A', 'B') or mapping.get('candidate_option') != ('B' if human == 'A' else 'A'):
        raise ValueError('invalid option origins')
    blind, metadata = mapping['blind_case'], mapping['context_metadata']
    case = trace['case']
    generated = 'B' if human == 'A' else 'A'
    if (blind['option_' + human] != case['human_reply']
            or blind['option_' + generated] != case['ai_replies']
            or metadata.get('source_chat_id') != case['source_chat_id']):
        raise ValueError('blind replies/chat differ from source trace')
    correction = _unique([event['data'] for event in events
                           if event.get('kind') == 'correction'], 'saved score')
    probability = correction.get('small_model_probability_a')
    if (type(probability) not in (int, float) or not math.isfinite(probability)
            or not 0 <= probability <= 1 or correction.get('decision_policy') != 'gbdt_only'):
        raise ValueError('missing/invalid saved probability')
    predicted = 'A' if probability >= .5 else 'B'
    correct = predicted == human
    if (correction.get('human_option') != predicted
            or correct is not record[branch + '_correct']
            or correction.get('identified_ai') is not correct
            or operation.get('result', {}).get('identified_ai') is not correct):
        raise ValueError('saved score/decision differs from final record')
    return operation, dict(human_option=human, blind=blind, metadata=metadata,
        probability_human=probability if human == 'A' else 1 - probability,
        probability_a=probability)


class SavedSearch:
    """Rebuild admitted evidence from frozen bindings, never saved tool handles."""

    def __init__(self, directory, spec):
        self.root = Path(directory).parent.parent / 'judges'
        self.spec, self.backgrounds, self.evidence = spec, {}, {}

    def admit(self, branch, case, blind):
        if branch not in self.backgrounds:
            from src.judge.wiki_search import SearchBackground
            from src.share.versions import validate_binding
            directory = self.root / valid_name(self.spec[branch + '_ref'])
            config = read_json(directory / 'config.json')
            if config.get('feature_channel') != search.CHANNEL or config.get('decision_policy') != 'gbdt_only':
                raise ValueError('saved Wiki search differs from frozen Judge channel')
            validate_binding(config)
            self.backgrounds[branch] = SearchBackground(config)
            self.evidence[branch] = dict(config_sha256=sha256_file(directory / 'config.json'),
                                        judge=directory.name)
        if self.backgrounds[branch].query(case) != blind.get('background'):
            raise ValueError('saved Wiki background differs from reconstructed source-bound evidence')


def _observation(trace, record, branch, *, saved_search=None):
    operation, decision = _decision(trace, record, branch)
    events, blind = operation.get('events', []), decision['blind']
    saved = [event['data'] for event in events
        if event.get('kind') == 'features' and event.get('data', {}).get('valid') is True
        and 'parsed' in event['data']]
    channels = {data.get('channel') for data in saved} - {None}
    channel = None
    if branch == 'candidate' or channels:
        if utterance.CHANNEL in channels and channels <= {role.CHANNEL, utterance.CHANNEL}:
            channel = utterance
        elif wiki.CHANNEL in channels and channels <= {role.CHANNEL, wiki.CHANNEL}:
            channel = wiki
        elif search.CHANNEL in channels and channels <= {role.CHANNEL, search.CHANNEL}:
            channel = search
        elif len(channels) == 1:
            channel = _channel(next(iter(channels)))
        else:
            raise ValueError(branch + ' feature channel missing/ambiguous')
        features = _unique([data['parsed'] for data in saved
                            if data.get('channel') == channel.CHANNEL], 'saved features')
        if channel is search:
            if saved_search is None:
                raise ValueError('Wiki search diagnostics require reconstructed source-bound evidence')
            saved_search.admit(branch, trace['case'], blind)
        features = channel.parse_response(json.dumps(features), blind)
        if channel is search:
            from src.judge.wiki_search import evidence_blind
            decision['wiki_evidence'] = evidence_blind(blind, features['wiki_queries'])['background']
        # Independent extractors emit their base, role and full observations.
        # Role events may retain the same object later extended by Wiki extraction.
        # Accept exact full observations or channel prefixes, never conflicting copies.
        for data in saved:
            allowed = [features]
            if channel in (role, utterance, wiki, search):
                if data.get('channel') != role.CHANNEL:
                    allowed.append(features['base'])
                if channel in (utterance, wiki, search):
                    allowed.append({name: features[name] for name in ('base', 'response_role')})
            if data['parsed'] not in allowed:
                raise ValueError('saved feature prefix differs from full observation')
    else:
        features = _unique([data['parsed'] for data in saved], 'saved features')
        if set(features) != {'option_A', 'option_B'}:
            raise ValueError('baseline features are not the original base channel')
    ownership = _ownership(operation, decision, channel)
    return {**decision, 'features': features, 'ownership': ownership,
            'feature_channel': channel.CHANNEL if channel else None}


def _ownership(operation, decision, channel):
    saved = [event['data'] for event in operation.get('events', [])
             if event.get('kind') == 'ownership_features']
    if not saved:
        if channel is role:
            raise ValueError('response-role ownership evidence missing')
        return dict(status='not_applicable' if channel in (utterance, wiki, search) else 'not_recorded')
    if channel in (utterance, wiki, search):
        raise ValueError('additive channel unexpectedly contains ownership override')
    from src.judge.diagnostics.ownership_report import _observation as observe_ownership
    result = observe_ownership(operation)
    probabilities = saved[0]['decision']
    if probabilities['probability_a'] != decision['probability_a']:
        raise ValueError('ownership probability differs from final saved score')
    base = probabilities['base_probability_a']
    return dict(status='ok', **result,
                base_probability_human=base if decision['human_option'] == 'A' else 1 - base)


def _families(observation, option):
    features = observation['features']
    if 'identity' in features:
        return features['identity'][option]
    result = {'response_role': features['response_role'][option]}
    if 'utterance_attribution' in features:
        value = features['utterance_attribution'][option]
        context = joint.build_input(observation['blind'])['context']
        vector = utterance.observation_vector(value, context)
        result['utterance_attribution'] = dict(**value, states=[
            state for state, active in zip(utterance.OBSERVATIONS, vector) if active])
    if 'wiki_conflict' in features:
        value = features['wiki_conflict'][option]
        result['wiki_conflict'] = dict(**value, states=[state for state, active in
            zip(wiki.OBSERVATIONS, wiki.observation_vector(value)) if active])
    return result


def _paired(rows):
    counts = Counter()
    for row in rows:
        baseline, candidate = row['baseline_correct'], row['candidate_correct']
        cohort = ('both_correct' if baseline and candidate else 'regressed' if baseline
                  else 'improved' if candidate else 'both_wrong')
        counts[cohort] += 1
        counts['baseline_correct'] += baseline
        counts['candidate_correct'] += candidate
    total = len(rows)
    return dict(total=total, **{name: counts[name] for name in COHORTS},
        baseline_correct=counts['baseline_correct'], candidate_correct=counts['candidate_correct'],
        baseline_accuracy=counts['baseline_correct'] / total if total else None,
        candidate_accuracy=counts['candidate_correct'] / total if total else None,
        net=counts['improved'] - counts['regressed'])


def _changes(baseline, candidate):
    changed = {}
    for origin in ('human', 'generated'):
        left = 'option_' + (baseline['human_option'] if origin == 'human'
                           else ('B' if baseline['human_option'] == 'A' else 'A'))
        right = 'option_' + (candidate['human_option'] if origin == 'human'
                            else ('B' if candidate['human_option'] == 'A' else 'A'))
        before = baseline['features'].get('base', baseline['features'])[left]
        after = candidate['features']['base'][right]
        if set(before) != set(after):
            raise ValueError('base feature schema differs between branches')
        changed[origin] = {name: dict(baseline=before[name], candidate=after[name])
                           for name in before if before[name] != after[name]}
    return changed


class SavedAttribution:
    """TreeSHAP of a frozen scorer, accepted only when saved probabilities match."""

    def __init__(self, directory):
        directory = Path(directory)
        config = read_json(directory / 'config.json')
        self.channel = _channel(config.get('feature_channel'))
        if config.get('decision_policy') != 'gbdt_only':
            raise ValueError('attribution requires a frozen joint identity GBDT')
        assets = {}
        for name in ('base_layout.json', 'feature_channel.json', 'scorer.json'):
            actual = sha256_file(directory / name)
            if config.get('assets', {}).get(name) != actual:
                raise ValueError('attribution asset binding differs: ' + name)
            assets[name] = actual
        layout = read_json(directory / 'base_layout.json')
        channel = read_json(directory / 'feature_channel.json')
        self.layout = self.channel.load_layout(layout)
        extra = ([*role.FEATURE_NAMES, *self.channel.FEATURE_NAMES] if self.channel in (utterance, wiki, search)
                 else role.FEATURE_NAMES if self.channel is role else self.channel.IDENTITY_NAMES)
        self.names = [*layout['feature_names'], *extra]
        if channel.get('channel') != self.channel.CHANNEL or channel.get('feature_names') != self.names:
            raise ValueError('attribution feature vocabulary differs')
        self.scorer = GBDTScorer(read_json(directory / 'scorer.json'))
        if self.scorer.dimensions != len(self.names):
            raise ValueError('attribution scorer dimensions differ')
        self.evidence = dict(assets=assets, config_sha256=sha256_file(directory / 'config.json'),
            feature_channel=self.channel.CHANNEL,
            vectorizer_sha256=sha256_file(Path(self.channel.__file__)),
            acceptance='Per-case saved probability and additive logit agreement, not a new evaluation')

    def explain(self, observations):
        vectors = [vector for observation in observations for vector in self.channel.option_vectors(
            self.layout, observation['features'], observation['blind'], observation['metadata'])]
        matrix = self.scorer._xgb.DMatrix(np.asarray(vectors), nthread=1)
        scores = self.scorer._booster.predict(matrix, output_margin=True)
        contributions = self.scorer._booster.predict(matrix, pred_contribs=True)
        if (scores.shape != (len(vectors),) or contributions.shape != (len(vectors), len(self.names) + 1)
                or not np.isfinite(scores).all() or not np.isfinite(contributions).all()):
            raise ValueError('invalid TreeSHAP output')
        explanations = []
        for index, observation in enumerate(observations):
            offset = 2 * index
            margin = float(scores[offset] - scores[offset + 1])
            probability = float(expit(margin))
            sign = 1 if observation['human_option'] == 'A' else -1
            delta = sign * (contributions[offset] - contributions[offset + 1])
            error = abs(probability - observation['probability_a'])
            additive_error = abs(float(delta.sum()) - sign * margin)
            if error > 1e-5 or additive_error > 1e-5:
                explanations.append(dict(status='gap', reason='saved probability/additive logit differs',
                                         probability_error=error, additive_error=additive_error))
                continue
            grouped = defaultdict(float)
            for name, contribution in zip(self.names, delta[:-1]):
                family = (name.split('=', 1)[0] if name.startswith(
                    ('identity:', 'response_role=', 'utterance_attribution=', 'wiki_conflict=')) else 'base')
                grouped[family] += float(contribution)
            identity = sum(value for name, value in grouped.items() if name.startswith('identity:'))
            ordered = sorted(zip(self.names, delta[:-1]), key=lambda item: float(item[1]))
            explanations.append(dict(status='ok', human_logit=sign * margin,
                base_logit=grouped['base'], identity_logit=identity, bias_logit=float(delta[-1]),
                response_role_logit=grouped.get('response_role', 0.0),
                utterance_attribution_logit=grouped.get('utterance_attribution', 0.0),
                wiki_conflict_logit=grouped.get('wiki_conflict', 0.0),
                families=dict(grouped), probability_error=error, additive_error=additive_error,
                strongest_against_human=[dict(feature=name, logit=float(value))
                                         for name, value in ordered[:6]],
                strongest_for_human=[dict(feature=name, logit=float(value))
                                     for name, value in reversed(ordered[-6:])]))
        return explanations


def _adverse(entry):
    identity = entry['identity']['human']
    if not ADVERSE.keys() <= identity.keys():
        return None
    return any(identity[name]['state'] in values for name, values in ADVERSE.items())


def _both_insufficient(entry):
    identity = entry['identity']
    if any('information_coverage' not in identity[origin] for origin in ('human', 'generated')):
        return None
    return all(identity[origin]['information_coverage']['state'] == 'insufficient'
               for origin in ('human', 'generated'))


def _summary(entries, families):
    states = {origin: {family: Counter() for family in families}
              for origin in ('human', 'generated')}
    changed = {origin: Counter() for origin in states}
    for entry in entries:
        for origin in states:
            for family in entry['identity'][origin]:
                observation = entry['identity'][origin][family]
                states[origin][family].update(observation.get('states', [observation.get('state')]))
            changed[origin].update(entry['base_changes'][origin].keys())
    attributed = [entry['attribution'] for entry in entries if entry.get('attribution', {}).get('status') == 'ok']
    family_names = sorted({name for value in attributed for name in value['families']})
    overrides = [entry['baseline_ownership'] for entry in entries
                 if entry['baseline_ownership']['status'] == 'ok']
    return dict(cases=len(entries), states=states, base_changes=changed,
        base_changed_cases=sum(any(entry['base_changes'].values()) for entry in entries),
        human_adverse_state_cases=(sum(_adverse(entry) is True for entry in entries)
                                  if ADVERSE.keys() <= families.keys() else None),
        both_insufficient_cases=(sum(_both_insufficient(entry) is True for entry in entries)
                                 if 'information_coverage' in families else None),
        baseline_ownership=dict(observed=len(overrides),
            statuses=dict(Counter(entry['baseline_ownership']['status'] for entry in entries)),
            **{name: sum(value[name] for value in overrides)
               for name in ('triggered', 'helped', 'harmed')}),
        attribution=dict(covered=len(attributed),
            mean_family_logit={name: sum(value['families'].get(name, 0) for value in attributed) / len(attributed)
                               for name in family_names},
            identity_against_human=sum(value['identity_logit'] < -1e-6 for value in attributed),
            base_against_human=sum(value['base_logit'] < -1e-6 for value in attributed),
            base_favors_human_identity_opposes=sum(value['base_logit'] > 1e-6
                and value['identity_logit'] < -1e-6 for value in attributed)))


def build_report(directory, *, judge_directory=None):
    directory = Path(directory)
    spec = read_json(directory / 'spec.json')
    if spec.get('kind') != 'judge_eval' or spec.get('protocol', {}).get('flip_extra_rounds') != 0:
        raise ValueError('identity report requires a single-vote Judge comparison')
    if judge_directory is not None and Path(judge_directory).name != spec.get('candidate_ref'):
        raise ValueError('attribution Judge differs from experimental candidate')
    final, retries = summarize_final_records(directory / 'cases.jsonl')
    saved_search = SavedSearch(directory, spec)
    successful = [row for row in final.values() if row.get('status') == 'ok']
    populations = defaultdict(list)
    entries, gaps, observations = [], [], []
    for record in successful:
        case_id = record['case_id']
        try:
            trace = tracing.read(directory, record.get('trace_ref', ''))
            if trace.get('case_id') != case_id or trace.get('status') != 'ok':
                raise ValueError('trace identity/status differs')
            chat_type = trace['case']['chat_type']
            if chat_type not in ('group', 'private'):
                raise ValueError('unknown chat type')
            populations[chat_type].append(record)
            baseline, candidate = (_observation(trace, record, branch, saved_search=saved_search)
                                   for branch in ('baseline', 'candidate'))
            human = candidate['human_option']
            cohort = next(name for name in COHORTS if _paired([record])[name])
            entry = dict(case_id=case_id, trace_ref=record['trace_ref'], chat_type=chat_type,
                chat_id=trace['case']['source_chat_id'], chat_name=trace['case'].get('chat_name', ''), cohort=cohort,
                baseline_probability_human=baseline['probability_human'],
                candidate_probability_human=candidate['probability_human'],
                identity={origin: _families(candidate, 'option_' + option)
                          for origin, option in (('human', human), ('generated', 'B' if human == 'A' else 'A'))},
                baseline_ownership=baseline['ownership'], candidate_ownership=candidate['ownership'],
                feature_channel=candidate['feature_channel'],
                wiki_queries=candidate['features'].get('wiki_queries'),
                wiki_evidence=candidate.get('wiki_evidence'),
                base_changes=_changes(baseline, candidate),
                replies={origin: candidate['blind']['option_' + option]
                         for origin, option in (('human', human), ('generated', 'B' if human == 'A' else 'A'))},
                context=joint.build_input(candidate['blind'])['context'])
            entries.append(entry)
            observations.append(candidate)
        except (OSError, ValueError, KeyError, TypeError, ConfigError) as exc:
            gaps.append(dict(case_id=case_id, trace_ref=record.get('trace_ref'), reason=str(exc)))
    attribution_evidence = None
    if judge_directory is not None and entries:
        scorer = SavedAttribution(judge_directory)
        attribution_evidence = scorer.evidence
        for entry, explanation in zip(entries, scorer.explain(observations)):
            entry['attribution'] = explanation
            if explanation['status'] != 'ok':
                gaps.append(dict(case_id=entry['case_id'], stage='attribution', reason=explanation['reason']))
    families = dict.fromkeys(family for entry in entries for family in entry['identity']['human'])
    if not families:
        families = dict.fromkeys(joint.FEATURES)
    summaries = {population: {cohort: _summary([entry for entry in entries
        if (population == 'all' or entry['chat_type'] == population) and entry['cohort'] == cohort], families)
        for cohort in COHORTS} for population in ('all', 'group', 'private')}
    chats = defaultdict(list)
    for entry in entries:
        if entry['chat_type'] == 'group':
            chats[entry['chat_id']].append(entry)
    concentration = sorted([dict(chat_id=chat_id, chat_name=rows[0]['chat_name'], cases=len(rows),
        regressed=sum(row['cohort'] == 'regressed' for row in rows),
        improved=sum(row['cohort'] == 'improved' for row in rows)) for chat_id, rows in chats.items()],
        key=lambda row: (row['regressed'] - row['improved'], row['regressed']), reverse=True)
    return dict(schema=1, experiment=directory.name, diagnostic_only=True, model_requests=0,
        evaluation_started=False, training_started=False, adoption_changed=False,
        conditions={name: spec.get(name) for name in
                    ('data_ref', 'dataset', 'pack_ref', 'baseline_ref', 'candidate_ref', 'protocol')},
        inputs={name: sha256_file(directory / name) for name in ('spec.json', 'cases.jsonl')},
        final_cases=len(final), successful_cases=len(successful), failed_cases=len(final) - len(successful),
        retries=retries, paired={'all': _paired(successful),
                                **{name: _paired(populations[name]) for name in ('group', 'private')}},
        coverage=dict(saved_feature_pairs=len(entries), chat_type_known=sum(map(len, populations.values()))),
        summaries=summaries, group_concentration=concentration, evidence_gaps=gaps,
        attribution_evidence=attribution_evidence, search_evidence=saved_search.evidence, entries=entries,
        interpretation=[
            'Final successful records only; first-round equals formal single-vote decisions. No new requests.',
            'Adverse identity states on human replies are extraction observations, not verified semantic errors.',
            'Unknown/insufficient do not mean wrong. Both-insufficient is not discriminative evidence.',
            'Metrics for absent feature families are null (not applicable); ownership states carry no built-in penalty.',
            'Base changes are measured per case; paired outcomes do not isolate extraction, fitted weights or override removal.',
            'Utterance states are multi-hot observations; unknown/quoted/mixed states do not establish a wrong attribution.',
            'Baseline ownership evidence separates pre-override scores from final scores; absent evidence is not zero effect.',
            'TreeSHAP explains the candidate saved logit only, conditional on matching saved probabilities.',
            'Negative logit contributions favor the generated reply; reasons/references/comparisons are not scored.',
            'TreeSHAP is not a causal ablation or the effect of removing/retraining a feature.',
            'Missing evidence remains a coverage gap and is not counted as an absent adverse state.'])


def write_report(report, output):
    output = Path(output)
    write_json(output / 'report.json', report)
    lines = ['# 判官配对结果：既有实录离线分析', '',
        '只读取已存结果与冻结权重；不重跑评测、不调用模型、不训练、不更换现用版本。', '',
        '## 同批配对结果', '', '| 人口 | 题数 | 基线正确 | 候选正确 | 改善 | 退步 | 共同正确 | 共同错误 | 净变化 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in ('all', 'group', 'private'):
        row = report['paired'][name]
        lines.append('| ' + ' | '.join(str(value) for value in (name, row['total'], row['baseline_correct'],
            row['candidate_correct'], row['improved'], row['regressed'], row['both_correct'], row['both_wrong'], row['net'])) + ' |')
    lines.extend(['', '## 证据覆盖', '', json.dumps(report['coverage'], ensure_ascii=False),
                  '缺口：' + str(len(report['evidence_gaps'])), '',
        '## 群聊分层统计', '', '以下状态来自原抽取，不等于人工核实的真实错位。各指标可重叠，不能相加。',
        '逐题列出基础提取变化与基线规则改判；整体差异不能全部归因于新增特征。',
        '言论归属为多状态同时存在的编码；未知、转述和来源混合不直接代表错误。',
        '通道未定义的指标记为 null（不适用）；归属状态本身没有预设扣分。', '',
        '```json', json.dumps(report['summaries']['group'], ensure_ascii=False, indent=2), '```', '',
        '## 分数解释边界', '',
        'TreeSHAP仅拆解候选已存分数，逐题核对概率与加和误差。正贡献偏向真人，负贡献偏向生成回复。',
        '不是因果消融；不能据此声称删除某特征能提高多少题。理由、引用及比较说明不进入评分。', '',
        '## 群聊集中度（前十，证据覆盖人口）', '', '```json',
        json.dumps(report['group_concentration'][:10], ensure_ascii=False, indent=2), '```', '',
        '## 可直接审阅的正式群聊退步例', '', '按不同风险状态选择代表例，再按候选真人概率由低到高补足；非随机样本。'])
    regressions = sorted([entry for entry in report['entries']
                          if entry['chat_type'] == 'group' and entry['cohort'] == 'regressed'],
                         key=lambda entry: entry['candidate_probability_human'])
    selected = []
    for family, values in ADVERSE.items():
        match = next((entry for entry in regressions if entry not in selected
                      and entry['identity']['human'].get(family, {}).get('state') in values), None)
        if match:
            selected.append(match)
    both_unknown = next((entry for entry in regressions
                         if entry not in selected and _both_insufficient(entry)), None)
    if both_unknown:
        selected.append(both_unknown)
    selected.extend(entry for entry in regressions if entry not in selected)
    for entry in selected[:8]:
        lines.extend(['', '### ' + entry['case_id'], '',
            f"群：{entry['chat_name']}；原实录：`traces/{entry['trace_ref']}.json`", '',
            f"真人概率：基线 {entry['baseline_probability_human']:.4f} → 候选 {entry['candidate_probability_human']:.4f}", '',
            '```json', json.dumps({name: entry.get(name) for name in
                ('context', 'replies', 'identity', 'wiki_queries', 'wiki_evidence',
                 'base_changes', 'baseline_ownership', 'attribution')}, ensure_ascii=False, indent=2), '```'])
    lines.extend(['', '## 已知证据缺口', '', '```json',
                  json.dumps(report['evidence_gaps'], ensure_ascii=False, indent=2), '```'])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
