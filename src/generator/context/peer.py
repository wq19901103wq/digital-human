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
    addresses = [a for a in profile['addresses'] if (a['term'] in nearby or a['term'] in query)
                 and not any(a['term'] + '指' + a['name'] in text for text in facts)]
    cards = [c for c in profile['relations'] if c['text'] not in facts]
    anchors = {s.casefold() for s in focus.get('anchors', []) if isinstance(s, str) and len(s) >= 2 and s in query}
    topical = view == 'topic-v2'
    if topical:
        phrases = _phrases(turn_text(messages[target - 1]['text'])) & _phrases(focus['topic'])
    else:
        phrases = _phrases(query)
    best, chosen, matches = (), None, set()
    for pair in profile['pairs']:
        if pair['ts'] >= case['input_cutoff']['timestamp']:
            continue
        card = pair['card']
        text = (card['peer'] + '\n' + card['me']).casefold()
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
    return dict(status='hit' if cards or addresses else 'empty', account=hit['account'], cards=cards,
                group_addresses=addresses,
                selection=dict(target=target, related=focus['related'], pairs=len(profile['pairs']),
                               matched=sorted(matches), selected=chosen and chosen['source']))


def peer_material(speaker, hit):
    peer = dict(name=speaker, wiki_cards=hit['cards'])
    context = dict(peers=[peer])
    material = [dict(kind='peer_context', **peer)]
    if hit.get('group_addresses'):
        context['group_addresses'] = hit['group_addresses']
        material.extend(dict(kind='group_address', **a) for a in hit['group_addresses'])
    return context, material
