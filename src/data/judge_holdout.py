"""Label-blind source grouping for controlled internal Judge comparisons."""
import math

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError


def chat_holdout(rows, *, training_chats=()):
    """Hold out 20% of whole real-source chats, keeping adjacent events together.

    Synthetic fact variants require their own group binding and are not inputs
    to this real-source-only diagnostic.
    """
    groups, sources = {}, {}
    for row in rows:
        chat, source = row.get('source_chat_id'), row.get('source_case_id')
        if not chat or not source:
            raise ConfigError('内部留出缺少来源聊天或原题身份')
        if source in sources and sources[source] != chat:
            raise ConfigError('同一原题绑定了不同来源聊天，不能按聊天留出')
        sources[source] = chat
        groups.setdefault(chat, []).append(row['case_id'])
    if len(groups) < 2:
        raise ConfigError('内部留出至少需要两个来源聊天')
    ordered = sorted(groups, key=lambda chat: digest(['chat_holdout_v1', chat]))
    training_chats = set(training_chats)
    if not training_chats <= groups.keys():
        raise ConfigError('示例聊天不属于认证训练材料')
    eligible = [chat for chat in ordered if chat not in training_chats]
    if not eligible:
        raise ConfigError('示例聊天之外没有可留出的来源聊天')
    test = set(eligible[:min(len(groups)-1, math.ceil(len(groups)*.2))])
    result = dict(policy='whole_source_chat_sha256_20pct_v1',
        source_grouping='whole_chat_real_source_rows_only',
        groups={chat: dict(split='test' if chat in test else 'train', case_ids=groups[chat])
                for chat in ordered},
        train=[i for i, row in enumerate(rows) if row['source_chat_id'] not in test],
        test=[i for i, row in enumerate(rows) if row['source_chat_id'] in test])
    if training_chats:
        result.update(policy='whole_source_chat_sha256_20pct_examples_train_v1',
                      example_training_chats=sorted(training_chats))
    return result


def bind_feature_examples(document, rows):
    """Bind annotations to certified training rows; review paths grant no trust."""
    if (not isinstance(document, dict)
            or document.get('schema') != 'ownership-retained-materials-v1'
            or document.get('kind') != 'review_annotations_only'
            or not isinstance(document.get('rows'), list) or not document['rows']):
        raise ConfigError('归属示例需要已保留的训练内审阅材料')
    by_id = {}
    for row in rows:
        by_id.setdefault(row['case_id'], []).append(row)
    examples, chats, seen = [], set(), set()
    for review in document['rows']:
        cid = review['case_id']
        matches = by_id.get(cid, [])
        if len(matches) != 1 or cid in seen:
            raise ConfigError('归属示例必须唯一绑定认证训练题')
        row = matches[0]
        blind = row['blind']
        if (row.get('split') != 'train' or not row.get('source_chat_id')
                or review.get('context') != blind['context_original']
                or review.get('A') != blind['option_A'] or review.get('B') != blind['option_B']
                or not review.get('decision', {}).get('retained')
                or not isinstance(review.get('features'), dict)):
            raise ConfigError('归属示例必须逐字复用认证训练内上下文与回复')
        examples.append((blind, review['features']))
        chats.add(row['source_chat_id'])
        seen.add(cid)
    return examples, chats
