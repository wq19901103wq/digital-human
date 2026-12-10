import json

import pytest

from src.data import judge_population
from src.infrastructure.config import ConfigError, sha256_file


def population():
    protocol = dict(acceptance_start=300, unseen_chat_ids=['unseen-group', 'unseen-private'],
        training_total=2, development_total=4, familiar_weight=.5, training_group_weight=.5,
        group_weight=.5, learning_chat_cap=1, evaluation_chat_cap=1, seed=42)
    rows = []
    for window, timestamp in (('train', 120), ('dev', 220)):
        for cohort in ('familiar', 'unseen'):
            for kind in ('group', 'private'):
                identity = f'{window}-{cohort}-{kind}'
                chat = f'{cohort}-{kind}'
                rows.append(dict(id=identity, relationship=kind, familiarity='familiar',
                    source_span=dict(chat_id=chat, start_timestamp=timestamp, end_timestamp=timestamp + 2),
                    input_cutoff=dict(timestamp=timestamp + 1), context_message_ids=[identity + '-c'],
                    reply_message_ids=[identity + '-r']))
    return rows, protocol


def select(rows, protocol, **overrides):
    return judge_population.select_population(rows, protocol,
        **({'information_end': 100, 'development_start': 200, 'protected_ids': set()} | overrides))


def test_population_preserves_cohorts_and_excludes_heldout_training():
    rows, protocol = population()
    result = select(rows, protocol)
    assert result['feasible']
    assert result['selection']['training']['total'] == 2
    assert result['selection']['development_familiar']['total'] == 2
    assert result['selection']['development_unseen']['total'] == 2
    assert result['capacity']['training']['group']['available'] == 1
    assert select(list(reversed(rows)), protocol) == result


@pytest.mark.parametrize('field', ['context_message_ids', 'reply_message_ids'])
def test_population_blocks_protected_context_and_answers(field):
    rows, protocol = population()
    result = select(rows, protocol, protected_ids={rows[0][field][0]})
    assert not result['feasible']
    assert result['excluded']['protected_message_overlap'] == 1
    assert result['capacity']['training']['group']['capacity'] == 0


def test_population_rejects_static_learning_and_cross_window_fragments():
    rows, protocol = population()
    rows[0]['source_span']['start_timestamp'] = 100
    rows[-1]['source_span']['end_timestamp'] = 300
    result = select(rows, protocol)
    assert not result['feasible']
    assert result['capacity']['training']['group']['capacity'] == 0
    assert result['capacity']['development_unseen']['private']['capacity'] == 0
    with pytest.raises(ConfigError, match='分界'):
        select(rows, protocol, development_start=300)


def test_population_chat_cap_is_not_silently_relaxed():
    rows, protocol = population()
    protocol['training_total'] = 4
    rows.extend([{**row, 'id': row['id'] + '-extra'} for row in rows[:2]])
    result = select(rows, protocol)
    assert not result['feasible']
    assert result['capacity']['training']['group']['available'] == 2
    assert result['capacity']['training']['group']['capacity'] == 1


def test_read_only_plan_binds_inputs_and_does_not_certify_or_publish(tmp_path):
    rows, protocol = population()
    directory, generator = tmp_path / 'd-parent', tmp_path / 'g-current'
    directory.mkdir()
    generator.mkdir()
    pool = directory / 'fewshot_pool.jsonl'
    pool.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    roles = {}
    for role in ('development', 'judge_development', 'fixed_test'):
        path = directory / (role + '.jsonl')
        path.write_text('')
        roles[role] = dict(file=path.name, sha256=sha256_file(path))
    purpose = dict(history_policy='complete_before_input_v1', protocol=protocol, roles=roles)
    (directory / 'purposes.json').write_text(json.dumps(purpose))
    (directory / 'report.json').write_text(json.dumps(dict(review_status='approved',
        history_policy=purpose['history_policy'], examples_sha256=sha256_file(pool))))
    (generator / 'learning.json').write_text(json.dumps(dict(verified=True, information_end=100)))
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    result = judge_population.plan(directory, generator, development_start=200)
    assert result['feasible']
    assert result['model_requests'] == 0
    assert result['data_version_created'] is False
    assert result['source_certification_completed'] is False
    assert result['preserve_fixed_sha256'] == roles['fixed_test']['sha256']
    assert before == {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    pool.write_text(pool.read_text() + '\n')
    with pytest.raises(ConfigError, match='历史池'):
        judge_population.plan(directory, generator, development_start=200)
