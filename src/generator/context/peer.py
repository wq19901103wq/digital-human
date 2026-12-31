"""Select background for an already resolved account in the current conversation."""
import re

from ..material_agent import turn_text


def _phrases(text):
    return set(re.findall(r'(?=(\w{3}))', text.casefold()))


def select_peer(hit, case, parts, *, view='scene-v1'):
    if hit['status'] != 'hit':
        return hit
    profile = hit['profile']
    messages = case['context']
    target = parts['target_line']
    focus = parts['focus']
    query = '\n'.join(turn_text(messages[i - 1]['text']) for i in [*focus['related'], target])
    # A nearby mention can name someone other than the selected sender.
    nearby = '\n'.join(m['text'] for m in messages[max(0, target - 4):target - 1])
    facts = [r['data'].get('text', '') for r in parts['materials']['records'] if r['source'] == 'wiki']
    delivery = view in ('scene-v4', 'scene-v5')
    if view in ('address-v3', 'address-v4', 'address-v5') or delivery:
        speaker = messages[target - 1]['sender']
        book = profile['addresses']
        parts['address_book'] = book
        addresses = [a for a in book if speaker in (a['term'], a['name'])
                     or a['term'] in nearby or a['term'] in query]
        if not delivery:
            return dict(status='hit', account=hit['account'], cards=profile['relations'],
                        group_addresses=addresses, selection=dict(target=target, speaker=speaker))
    else:
        addresses = [a for a in profile['addresses'] if (a['term'] in nearby or a['term'] in query)
                     and not any(a['term'] + '指' + a['name'] in text for text in facts)]
    cards = [c for c in profile['relations'] if c['text'] not in facts]
    anchors = {s.casefold() for s in focus.get('anchors', []) if isinstance(s, str) and len(s) >= 2 and s in query}
    topical = view == 'topic-v2'
    if delivery:
        terms = focus.get('peer_terms', [])
        anchors = {t.casefold() for t in terms if isinstance(t, str) and len(t.strip()) >= 2}
        phrases = set() if view == 'scene-v5' else (
            _phrases(turn_text(messages[target - 1]['text'])) & _phrases(focus['scene'] + '\n' + focus['intent']))
    elif topical:
        phrases = _phrases(turn_text(messages[target - 1]['text'])) & _phrases(focus['topic'])
    else:
        phrases = _phrases(query)
    best, chosen, matches = (), None, set()
    for pair in profile['pairs']:
        if pair['ts'] >= case['input_cutoff']['timestamp']:
            continue
        card = pair['card']
        text = (card['peer'] if delivery else card['peer'] + '\n' + card['me']).casefold()
        named = {a for a in anchors if a in text}
        if topical and anchors and not named:
            continue
        overlap = named | (phrases & _phrases(card['peer'] if topical else text))
        if not overlap or any(card['peer'] in t and card['me'] in t for t in facts):
            continue
        score = (len(named), len(overlap), pair['ts'])
        if score > best:
            best, chosen, matches = score, card, overlap
    if chosen:
        cards.append(chosen)
    return dict(status='hit' if delivery or cards or addresses else 'empty', account=hit['account'], cards=cards,
                group_addresses=addresses,
                selection=dict(target=target, related=focus['related'], pairs=len(profile['pairs']),
                               matched=sorted(matches), selected=chosen and chosen['source']))


def style_context(parts, examples, replies=()):
    context = parts.get('people_context') or {}
    if not examples or not parts.get('address_view'):
        return context, examples
    if parts['address_view'] != 'address-v4':
        text = '\n'.join(replies) if parts['address_view'] == 'address-v5' else examples
        known = context.get('group_addresses', [])
        extra = [a for a in parts.get('address_book', ()) if a['term'] in text and a not in known]
        if extra:
            context = dict(context, group_addresses=known + extra)
    return context, '示例里的称呼只对应当时的人。接当前发言时按本次对话和群内称呼认人，别从昵称猜姓氏。\n' + examples


def review_context(parts, draft, prompt):
    people = parts.get('people_material') or []
    if parts.get('address_view'):
        people = [p for p in people if p['kind'] != 'group_address']
        text = '\n'.join(draft)
        used = [dict(kind='group_address', **a) for a in parts.get('address_book', ()) if a['term'] in text]
        if used:
            people.extend(used)
            prompt += ('\n按本群称呼核对草稿在叫谁。只在确实叫错人时退回。'
                       '分清引用、谈论第三人和有意的玩笑，称呼未知不算矛盾。')
    return people, prompt


def peer_material(speaker, hit, *, compact=False):
    context, material = {}, []
    if hit['cards'] or not compact:
        peer = dict(name=speaker, wiki_cards=hit['cards'])
        context['peers'] = [peer]
        material.append(dict(kind='peer_context', **peer))
    if hit.get('group_addresses'):
        context['group_addresses'] = hit['group_addresses']
        material.extend(dict(kind='group_address', **a) for a in hit['group_addresses'])
    return context, material
