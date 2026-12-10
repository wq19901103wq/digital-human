"""Label-free cached observations for a contribution GBDT ablation."""
import numpy as np

VERSION = 'cached_contribution_crosses_v1'
FEATURE_NAMES = (
    'repeat_low_context_over_explanation',
    'repeat_low_specificity_over_explanation',
    'repeat_social_action_context_fit',
    'repeat_task_action_context_fit',
)
SOCIAL_ACTIONS = frozenset(('confirm', 'agree', 'acknowledge_close', 'empathize_support', 'joke_tease'))
TASK_ACTIONS = frozenset(('answer_now', 'accept', 'refuse', 'defer', 'ask', 'clarify',
                          'supplement', 'correct', 'coordinate'))


def option_additions(features):
    """Return inputs only; their weights and final decision belong to GBDT."""
    vectors = []
    for option in ('option_A', 'option_B'):
        value = features['base'][option]
        repeat = float(value['repeats_context_needlessly'])
        fit, specific, excess = (float(value[name]) / 3 for name in
                                ('context_fit', 'specificity', 'over_explanation_signal'))
        action = value['reply_action']
        vectors.append(np.asarray((repeat * (1-fit) * excess,
            repeat * (1-specific) * excess, repeat * (action in SOCIAL_ACTIONS) * fit,
            repeat * (action in TASK_ACTIONS) * fit), dtype=float))
    return tuple(vectors)
