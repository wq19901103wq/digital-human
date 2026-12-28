"""Offline lexical observations on a judgejev state. No decisions or score weights."""
import re

_QUOTE = re.compile(r'\[引用\s|「引用[：:]')
_CLAUSE = re.compile(r'[\n，,。.!！?？；;：:]+')


def _body(text):
    parts = []
    start = 0
    while match := _QUOTE.search(text, start):
        parts.append(text[start:match.start()])
        opening = text[match.start()]
        closing = ']' if opening == '[' else '」'
        depth = 1
        start = match.end()
        while depth and start < len(text):
            depth += (text[start] == opening) - (text[start] == closing)
            start += 1
    parts.append(text[start:])
    return '\n'.join(parts).strip()


def features(state, markers, contrasts):
    """Return counts and independent indicators per marker, in configured order."""
    context = [(_body(m['text']), m['speaker']) for m in state['messages']]
    draft = [body for text in state['draft'] if (body := _body(text))]
    contrasts = tuple(contrasts)
    result = {}
    for marker in markers:
        hits = [(i, line, m.start()) for i, line in enumerate(draft)
                for m in re.finditer(re.escape(marker), line)]
        speakers = {speaker for text, speaker in context if hits and marker in text}
        result[marker] = dict(
            count=len(hits),
            opening=any(i == 0 and pos == 0 for i, _, pos in hits),
            later=any(i > 0 for i, _, _ in hits),
            closing=any(i == len(draft) - 1 and line.rstrip('。.!！?？~～…').endswith(marker)
                        for i, line, _ in hits),
            contrast=any(_CLAUSE.split(line[:pos])[-1].lstrip().startswith(contrasts)
                         for i, line, pos in hits),
            question=any('?' in line or '？' in line for _, line, _ in hits),
            self='self' in speakers,
            other=bool(speakers - {'self'}),
        )
    return result
