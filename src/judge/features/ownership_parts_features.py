"""Separate frozen extractors for base and ownership observations."""
from pathlib import Path

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.judge import lr_retrain
from .ownership_factor_features import OwnershipFactorChannel, CHANNEL as PARENT_CHANNEL

CHANNEL = 'base_ownership_parts_v1'
KIND = 'ownership_parts_gbdt_v1'
PARTS = ('base', 'ownership_factors')


def require_clients(config):
    if not isinstance(config, dict) or set(config) != set(PARTS):
        raise ConfigError('分部抽取必须分别冻结基础与归属模型配置')
    return config


class OwnershipPartsChannel(OwnershipFactorChannel):
    CHANNEL = CHANNEL

    def __init__(self, document):
        if not isinstance(document, dict) or document.get('channel') != CHANNEL:
            raise ConfigError('分部归属通道类型错误')
        super().__init__({**document, 'channel': PARENT_CHANNEL})
        self.document['channel'] = CHANNEL

    def require_policy(self, config, *, replay=None):
        super().require_policy(config, replay=replay)
        require_clients(config['feature_llm'])

    def channel_document(self, layout):
        result = super().channel_document(layout)
        result['channel'] = CHANNEL
        root = Path(__file__).parents[2]
        for name in ('judge/features/ownership_parts_features.py',
                     'judge/scoring/ownership_parts_runtime.py'):
            result['code'][name] = sha256_file(root / name)
        return result

    def extract(self, clients, blind, source_check=None):
        require_clients(clients)
        with tracing.step('feature_part', {'part': 'base'}) as event:
            original = lr_retrain.extract(clients['base'], blind, source_check)
            event['response'] = {'parsed': original}
        with tracing.step('feature_part', {'part': 'ownership_factors'}) as event:
            factors = self.factors.extract(clients['ownership_factors'], blind, source_check)
            event['response'] = {'parsed': factors}
        features = dict(base=original, ownership_factors=factors)
        tracing.note('features', dict(valid=True, parsed=features, channel=CHANNEL))
        return features
