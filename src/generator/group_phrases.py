"""Instance-selected spacing of optional interjections in live group drafts."""
from contextlib import contextmanager
import re

from src.infrastructure.config import ConfigError


class GroupPhrases:
    def __init__(self, config):
        self.hint = config.get('hint')
        self.seconds = config.get('repeat_seconds')
        self.group_turns = config.get('group_turns')
        self.recent_turns = config.get('recent_turns')
        self.recent_seconds = config.get('recent_seconds')
        self.group_seconds = config.get('group_seconds')
        limits = (self.seconds, self.group_turns, self.group_seconds, self.recent_turns, self.recent_seconds)
        terms = config.get('prefixes')
        cues = config.get('cues', [])
        standalone = config.get('standalone', [])
        if (not isinstance(self.hint, str) or not self.hint.strip() or '<' in self.hint or '>' in self.hint
                or any(type(n) is not int or n <= 0 for n in limits)
                or not isinstance(terms, list) or not terms or not isinstance(cues, list)
                or not all(isinstance(t, str) and t.strip() for t in terms + cues)
                or not isinstance(standalone, list) or not all(t in cues and t not in terms for t in standalone)):
            raise ConfigError('Invalid online group phrase settings')
        self.prefixes = set(terms)
        self.standalone = set(standalone)
        self.terms = self.prefixes.union(cues)
        pattern = '|'.join(map(re.escape, sorted(self.terms, key=len, reverse=True)))
        self.head = re.compile(r'^\s*(' + pattern + r')(?:[\s,，。!！?？…~～]+|$)')

    def blocked(self, sends, source, cutoff):
        # The ledger assigns one timestamp to all bubbles of a turn. Late confirmations
        # can arrive out of order. Never feed past message text into another chat.
        recent, local, hits = set(), set(), {}
        horizon = max(self.seconds, self.group_seconds, self.recent_seconds)
        for chat, at, text in sends:
            age = cutoff - at
            if not 0 <= age < horizon:
                continue
            turn = (at, chat)
            if age < self.recent_seconds:
                recent.add(turn)
            if chat == source and age < self.group_seconds:
                local.add(turn)
            match = self.head.match(text)
            if match:
                hits.setdefault(turn, set()).add(match[1])
        if not hits:
            return set()
        if (hits.keys() & set(sorted(recent)[-self.recent_turns:])
                or hits.keys() & set(sorted(local)[-self.group_turns:])):
            return self.terms.copy()
        return {term for (at, chat), words in hits.items() if cutoff - at < self.seconds for term in words}

    @contextmanager
    def prompt(self, builder, blocked):
        original = builder._group_draft_hints
        if not original or blocked != self.terms:
            yield
            return
        builder._group_draft_hints = lambda _: f'\n<skill>{self.hint}</skill>'
        try:
            yield
        finally:
            builder._group_draft_hints = original

    def trim(self, replies, blocked):
        """Only strip detached fillers or explicitly selected whole reactions."""
        result = []
        limited = set(blocked)
        for bubble in replies:
            while bubble and (match := self.head.match(bubble)):
                whole = match[1] in self.standalone and match.end() == len(bubble)
                if match[1] not in limited or not (whole or match[1] in self.prefixes):
                    limited.update(self.terms)
                    break
                bubble = bubble[match.end():]
            if bubble.strip():
                result.append(bubble)
        return result
