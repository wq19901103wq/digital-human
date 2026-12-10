"""Explicit dispatch; frozen identity channels never silently fall back."""
from src.infrastructure.config import ConfigError
from src.judge.features import identity_features
from src.judge.features import identity_refined_features
from src.judge.features import identity_background_features
from src.judge.features import identity_group_features
from src.judge.features import identity_ownership_features
from src.judge.features import response_role_features
from src.judge.features import utterance_attribution_features
from src.judge.features import utterance_correction_features
from src.judge.features import citation_features
from src.judge.features import reply_quality_features
from src.judge.features import wiki_conflict_features
from src.judge.features import wiki_search_features
from src.judge.features import ownership_factor_features
from src.judge.features import ownership_parts_features

KINDS = {'identity_feature_gbdt_v1': identity_features.CHANNEL,
         'identity_feature_gbdt_v2': identity_refined_features.CHANNEL,
         'identity_background_gbdt_v1': identity_background_features.CHANNEL,
         'identity_background_group_gbdt_v1': identity_group_features.CHANNEL,
         'identity_ownership_gbdt_v1': identity_ownership_features.CHANNEL,
         response_role_features.KIND: response_role_features.CHANNEL,
         utterance_attribution_features.KIND: utterance_attribution_features.CHANNEL,
         wiki_conflict_features.KIND: wiki_conflict_features.CHANNEL,
         wiki_search_features.KIND: wiki_search_features.CHANNEL,
         ownership_factor_features.KIND: ownership_factor_features.CHANNEL,
         ownership_parts_features.KIND: ownership_parts_features.CHANNEL}


def resolve(channel):
    if isinstance(channel, dict):
        if channel.get('channel') == ownership_parts_features.CHANNEL:
            return ownership_parts_features.OwnershipPartsChannel(channel)
        return ownership_factor_features.OwnershipFactorChannel(channel)
    for module in (identity_features, identity_refined_features, identity_background_features, identity_group_features,
                   identity_ownership_features, response_role_features, utterance_attribution_features,
                   utterance_correction_features, citation_features, reply_quality_features,
                   wiki_conflict_features, wiki_search_features):
        if channel == module.CHANNEL:
            return module
    raise ConfigError('unsupported training feature channel: ' + str(channel))


def runtime_class(channel):
    module = resolve(channel)
    from .identity_runtime import IdentityGBDTJudge
    from .identity_refined_runtime import RefinedIdentityGBDTJudge
    from .identity_background_runtime import BackgroundIdentityGBDTJudge
    from .identity_group_runtime import GroupPatternIdentityGBDTJudge
    from .identity_ownership_runtime import OwnershipFeatureGBDTJudge
    from .response_role_runtime import ResponseRoleJudge
    from .utterance_attribution_runtime import UtteranceAttributionGBDTJudge
    from .utterance_correction_runtime import UtteranceCorrectionJudge
    from .citation_runtime import CitationSupplementJudge
    from .reply_quality_runtime import ReplyQualityJudge
    from .wiki_conflict_runtime import WikiConflictGBDTJudge
    from .wiki_search_runtime import WikiSearchGBDTJudge
    from .ownership_factor_runtime import OwnershipFactorGBDTJudge
    from .ownership_parts_runtime import OwnershipPartsGBDTJudge
    return {identity_features.CHANNEL: IdentityGBDTJudge,
            identity_refined_features.CHANNEL: RefinedIdentityGBDTJudge,
            identity_background_features.CHANNEL: BackgroundIdentityGBDTJudge,
            identity_group_features.CHANNEL: GroupPatternIdentityGBDTJudge,
            identity_ownership_features.CHANNEL: OwnershipFeatureGBDTJudge,
            response_role_features.CHANNEL: ResponseRoleJudge,
            utterance_attribution_features.CHANNEL: UtteranceAttributionGBDTJudge,
            utterance_correction_features.CHANNEL: UtteranceCorrectionJudge,
            citation_features.CHANNEL: CitationSupplementJudge,
            reply_quality_features.CHANNEL: ReplyQualityJudge,
            wiki_conflict_features.CHANNEL: WikiConflictGBDTJudge,
            wiki_search_features.CHANNEL: WikiSearchGBDTJudge,
            ownership_factor_features.CHANNEL: OwnershipFactorGBDTJudge,
            ownership_parts_features.CHANNEL: OwnershipPartsGBDTJudge}[module.CHANNEL]


def for_spec(spec):
    if KINDS.get(spec['kind']) != (spec['feature_channel'].get('channel')
            if isinstance(spec['feature_channel'], dict) else spec['feature_channel']):
        raise ConfigError('联合训练类型与通道不符')
    return resolve(spec['feature_channel'])


def for_kind(kind):
    if kind not in KINDS:
        raise ConfigError('unsupported identity training kind: ' + str(kind))
    return resolve(KINDS[kind])
