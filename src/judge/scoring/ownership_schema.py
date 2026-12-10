"""Explicit, lossless sharing of repeated ownership evidence schemas."""
from copy import deepcopy
import json

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.judge.scoring import ownership_output


VARIANT = 'shared_evidence_refs_v1'


def validate_config(config):
    ownership_output.validate_config(config)
    if config.get('ownership_schema') != VARIANT:
        raise ConfigError('未知的归属证据 schema 变体')


def response_schema(schema):
    if schema is None:
        return None
    shared = deepcopy(schema)
    definitions = shared.setdefault('$defs', {})
    for option in ('option_A', 'option_B'):
        features = shared.get('properties', {}).get(option, {}).get(
            'properties', {}).get('features', {}).get('properties', {})
        groups = {}
        for feature in features.values():
            for branch in feature.get('anyOf', []):
                evidence = branch.get('properties', {}).get('evidence_refs', {})
                item = evidence.get('items', {})
                if item.get('type') == 'string' and 'enum' in item:
                    key = json.dumps(item, ensure_ascii=False, sort_keys=True)
                    groups.setdefault(key, []).append(evidence)
        for index, group in enumerate(groups.values()):
            name = f'{option}_feature_evidence_ref_{index}'
            if len(group) < 2 or name in definitions:
                continue
            definitions[name] = deepcopy(group[0]['items'])
            for evidence in group:
                evidence['items'] = {'$ref': f'#/$defs/{name}'}
    if not definitions and '$defs' not in schema:
        shared.pop('$defs')
    if len(json.dumps(shared, ensure_ascii=False)) < len(json.dumps(schema, ensure_ascii=False)):
        return shared
    return deepcopy(schema)


class _SharedEvidencePolicyClient(ownership_output._CompactPolicyClient):
    def cache_identity(self):
        return {**super().cache_identity(), 'ownership_schema': VARIANT,
                'ownership_schema_adapter': cache.code_digest(__file__)}

    def run(self, prompt, schema=None):
        return super().run(prompt, response_schema(schema))


class SharedEvidenceOwnershipJudge(ownership_output.CompactOwnershipJudge):
    def __init__(self, config, version_dir, *args, **kwargs):
        validate_config(config)
        super().__init__(config, version_dir, *args, **kwargs)
        self.ownership_client = _SharedEvidencePolicyClient(self.ownership_client.config, 'proposal')
        self.verification_client = _SharedEvidencePolicyClient(
            self.verification_client.config, 'reply_verification')
