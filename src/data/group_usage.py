"""Bounded lexical retrieval of prior utterances, without alias or fact inference."""
from bisect import bisect_left
from collections import defaultdict
import math
import re


def terms(text):
    result = set()
    for run in re.findall(r'[\u4e00-\u9fffA-Za-z0-9]+', text.casefold()):
        for size in range(2, min(6, len(run)) + 1):
            result.update(run[start:start + size] for start in range(len(run) - size + 1))
    return result


class GroupUsage:
    def __init__(self, messages):
        self.postings = defaultdict(list)
        for row in messages:
            if row.is_self or not row.text.strip() or len(row.text) > 400 or row.text.startswith('['):
                continue
            for term in terms(row.text):
                self.postings[term].append(row)

    def search(self, text, before, excluded):
        scores, rows, longest = defaultdict(float), {}, defaultdict(int)
        short = set(re.findall(r'@([\u4e00-\u9fffA-Za-z0-9]{2,20})', text.casefold()))
        short.update(re.findall(r'(?<![\u4e00-\u9fffA-Za-z0-9])[\u4e00-\u9fffA-Za-z0-9]{2}'
                                r'(?![\u4e00-\u9fffA-Za-z0-9])', text.casefold()))
        for term in sorted(terms(text)):
            messages = self.postings.get(term, ())
            end = bisect_left(messages, before, key=lambda row: row.timestamp)
            weight = len(term) ** 2 / math.log2(2 + end)
            for row in messages[max(0, end - 20):end]:
                if row.message_id in excluded:
                    continue
                identity = row.message_id
                scores[identity] += weight
                rows[identity] = row
                if len(term) >= 3 or term in short or re.search(r'[a-z]', term):
                    longest[identity] = max(longest[identity], len(term))
        selected, seen = [], set()
        for identity in sorted(scores, key=lambda key: (-scores[key], -rows[key].timestamp, key)):
            row = rows[identity]
            if not longest[identity] or row.text in seen:
                continue
            selected.append(row)
            seen.add(row.text)
            if len(selected) == 3:
                break
        return sorted(selected, key=lambda row: (row.timestamp, row.message_id))
