"""Bind the inherited training population to a separately frozen Wiki library."""
from copy import deepcopy

from src.infrastructure.config import ConfigError
from src.judge.features import wiki_search_features as channel
from src.judge.wiki_search import validate_policy
from src.share import versions as shares
from . import utterance_attribution_evidence as inherited, wiki_conflict_evidence as wiki


def source_binding(value, parent_spec):
    validate_policy(value)
    binding, context, files, directories = inherited.source_binding(value, parent_spec)
    info = shares.validate_binding(value['wiki_search'])
    path = info['dir'] / 'content' / 'library.json'
    if not path.is_file():
        raise ConfigError('Wiki search 必须绑定完整 library.json')
    return (binding, {**context, 'wiki_search': deepcopy(value['wiki_search'])},
            [*files, info['dir'] / 'manifest.json', path], [*directories, info['dir']])


def candidate_config(spec, assets):
    config = wiki.candidate_config(spec, assets)
    config.update(feature_channel=channel.CHANNEL, wiki_search=deepcopy(spec['wiki_search']))
    channel.require_policy(config)
    return config


def candidate_assets(spec):
    inherited.candidate_assets(spec)
    return {'prompt.md': channel.prompt_template().encode()}
