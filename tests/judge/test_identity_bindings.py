from copy import deepcopy

import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.judge.scoring import identity_bindings as bindings


@pytest.fixture
def transition(monkeypatch):
    frozen = dict(channel='identity_self_background_v1', prompt='unchanged',
                  feature_names=['unchanged'], code={'first.py': 'old', 'second.py': 'old'})
    current = {**deepcopy(frozen), 'code': {'first.py': 'new', 'second.py': 'new'}}
    monkeypatch.setattr(bindings, 'TRANSITIONS', frozenset({
        (frozen['channel'], digest(frozen['code']), digest(current['code']))}))
    return frozen, current


def test_compatibility_retains_frozen_identity_without_mutation(transition):
    frozen, current = transition
    before = deepcopy((frozen, current))
    assert bindings.bound_channel(frozen, current) is frozen
    assert bindings.bound_channel(current, current) is current
    assert (frozen, current) == before


@pytest.mark.parametrize('change', ['mixed', 'unknown', 'reverse', 'transitive',
                                   'prompt', 'features', 'channel', 'extra', 'missing'])
def test_compatibility_rejects_unreviewed_combinations_and_scoring_changes(transition, change):
    frozen, current = deepcopy(transition)
    if change == 'mixed':
        current['code']['second.py'] = 'old'
    elif change == 'unknown':
        current['code']['extra.py'] = 'unknown'
    elif change == 'reverse':
        frozen, current = current, frozen
    elif change == 'transitive':
        frozen = current
        current = {**current, 'code': {'first.py': 'next', 'second.py': 'next'}}
    elif change == 'prompt':
        current['prompt'] += 'changed'
    elif change == 'features':
        current['feature_names'].append('changed')
    elif change == 'channel':
        current['channel'] = 'identity_self_background_group_v1'
    elif change == 'extra':
        current['new_field'] = 'changed'
    else:
        current.pop('code')
    with pytest.raises(ConfigError) as error:
        bindings.bound_channel(frozen, current)
    assert f'channel={frozen["channel"]}' in str(error.value)
    assert f'frozen={digest(frozen)}' in str(error.value)
    assert f'current={digest(current)}' in str(error.value)


@pytest.fixture
def document_transition(monkeypatch):
    frozen = dict(channel='citation_supplement_v1', prompt='unchanged',
                  feature_names=['unchanged'], code={'transport.py': 'old'},
                  inherited_channel=dict(channel='parent', prompt='parent prompt',
                                         code={'transport.py': 'old'}))
    current = deepcopy(frozen)
    current['code']['transport.py'] = 'new'
    current['inherited_channel']['code']['transport.py'] = 'new'
    monkeypatch.setattr(bindings, 'DOCUMENT_TRANSITIONS', frozenset({
        (digest(frozen), digest(current))}))
    return frozen, current


def test_complete_document_transition_preserves_frozen_identity(document_transition):
    frozen, current = document_transition
    before = deepcopy((frozen, current))
    assert bindings.bound_channel(frozen, current) is frozen
    assert (frozen, current) == before


@pytest.mark.parametrize('change', ['mixed', 'reverse', 'transitive', 'parent_prompt',
                                   'prompt', 'features', 'channel', 'extra', 'missing'])
def test_document_transition_rejects_any_unreviewed_document(document_transition, change):
    frozen, current = deepcopy(document_transition)
    if change == 'mixed':
        current['inherited_channel']['code']['transport.py'] = 'old'
    elif change == 'reverse':
        frozen, current = current, frozen
    elif change == 'transitive':
        frozen = deepcopy(current)
        current['code']['transport.py'] = 'next'
    elif change == 'parent_prompt':
        current['inherited_channel']['prompt'] += 'changed'
    elif change == 'prompt':
        current['prompt'] += 'changed'
    elif change == 'features':
        current['feature_names'].append('changed')
    elif change == 'channel':
        current['channel'] = 'other'
    elif change == 'extra':
        current['new_field'] = 'changed'
    else:
        current.pop('code')
    with pytest.raises(ConfigError):
        bindings.bound_channel(frozen, current)
