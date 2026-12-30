from collections import Counter, defaultdict
from itertools import chain, islice
from math import isfinite


def _prefix_length(rows, predicate):
    """Find the end of a monotone prefix using the original gap comparison."""
    lo, hi = 0, len(rows)
    while lo < hi:
        mid = (lo + hi) // 2
        if predicate(rows[mid][0]):
            lo = mid + 1
        else:
            hi = mid
    return lo


class QueryMatchedConflicts:
    """Exact ordered candidate pairs, indexed by training queries rather than stored."""

    def __init__(self, historical, current):
        history = dict.fromkeys(map(tuple, historical))
        current = dict.fromkeys(map(tuple, current))
        self.historical = history.keys()
        self.fresh = dict.fromkeys(fact for fact in current if fact not in history)
        self.facts = tuple(dict.fromkeys(chain(history, current)))
        self.by_hr = defaultdict(list)
        self.by_rt = defaultdict(list)
        for fact in self.facts:
            h, r, t = fact
            self.by_hr[h, r].append(fact)
            self.by_rt[r, t].append(fact)
        self.count = sum(len(self.by_hr[h, r]) + len(self.by_rt[r, t]) - 2 for h, r, t in self.fresh)

    def __len__(self):
        return self.count

    def __iter__(self):
        for anchor in self.fresh:
            h, r, t = anchor
            for side, matches in (('tail_match', self.by_hr[h, r]), ('head_match', self.by_rt[r, t])):
                for alternative in matches:
                    if alternative != anchor:
                        yield self._candidate(alternative, anchor, side)

    def candidate_for(self, alternative, anchor):
        if anchor not in self.fresh or alternative == anchor:
            return None
        h, r, t = anchor
        ah, ar, at = alternative
        if ar != r or (ah != h and at != t):
            return None
        if alternative not in self.historical and alternative not in self.fresh:
            return None
        return self._candidate(alternative, anchor, 'tail_match' if ah == h else 'head_match')

    def groups_for(self, anchors):
        by_hr, by_rt = defaultdict(list), defaultdict(list)
        for anchor in dict.fromkeys(map(tuple, anchors)):
            if anchor not in self.fresh:
                continue
            h, r, t = anchor
            if len(self.by_hr[h, r]) > 1:
                by_hr[h, r].append(anchor)
            if len(self.by_rt[r, t]) > 1:
                by_rt[r, t].append(anchor)
        return [
            (side, items, index[key])
            for side, selected, index in (
                ('tail_match', by_hr, self.by_hr),
                ('head_match', by_rt, self.by_rt),
            )
            for key, items in selected.items()
        ]

    @staticmethod
    def pair_multiplicities(groups):
        """Count each fact's appearances on either side without forming pairs."""
        old_counts, new_counts = Counter(), Counter()
        for _, anchors, alternatives in groups:
            anchor_set = set(anchors)
            for old in alternatives:
                count = len(anchors) - (old in anchor_set)
                if count:
                    old_counts[old] += count
            for new in anchors:
                new_counts[new] += len(alternatives) - 1
        return old_counts, new_counts

    def _unlearning_ranges(self, groups, trust, tau, delta):
        for side, anchors, alternatives in groups:
            rows = [(trust[fact], fact) for fact in alternatives if isfinite(trust[fact])]
            if not rows:
                continue
            lowest = min(rows)[0]
            highest = max(rows)[0]
            if highest <= tau or highest - lowest <= delta:
                continue
            rows.sort(key=lambda row: row[0])
            # A strong anchor can override a strong historical fact, but not a strong peer.
            strong = [x for x in anchors if isfinite(trust[x]) and trust[x] > tau]
            weak = [x for x in anchors if isfinite(trust[x]) and trust[x] < tau]
            if strong:
                eligible = [row for row in rows if row[0] < tau or row[1] in self.historical]
                if eligible:
                    yield side, eligible, self._unlearning_bounds(strong, eligible, trust, tau, delta)
            if weak:
                yield side, rows, self._unlearning_bounds(weak, rows, trust, tau, delta)

    @staticmethod
    def _unlearning_bounds(anchors, rows, trust, tau, delta):
        for anchor in anchors:
            value = trust[anchor]
            end, start = 0, len(rows)
            if value > tau and value - rows[0][0] > delta:
                end = _prefix_length(rows, lambda other: value - other > delta)
            elif value < tau and rows[-1][0] - value > delta:
                start = _prefix_length(rows, lambda other: other <= tau or other - value <= delta)
            yield anchor, end, start

    def _candidate(self, old, new, side):
        return {'old': old, 'new': new, 'constraint': side,
                'alternative_is_historical': old in self.historical}

    def iter_unlearnable(self, groups, trust, tau, delta):
        """Yield all pairs satisfying either SCU decision, not a ranked subset."""
        for side, rows, bounds in self._unlearning_ranges(groups, trust, tau, delta):
            for anchor, end, start in bounds:
                for i in chain(range(end), range(start, len(rows))):
                    yield self._candidate(rows[i][1], anchor, side)

    def topk_unlearnable(self, groups, trust, tau, delta, k):
        """Return budgeted SCU pairs and the full CAR suppression set."""
        selected, removed = [], set()
        for side, rows, bounds in self._unlearning_ranges(groups, trust, tau, delta):
            largest_prefix = 0
            for anchor, end, start in bounds:
                largest_prefix = max(largest_prefix, end)
                if start < len(rows):
                    removed.add(anchor)
                # A high-trust anchor can suppress alternatives; a low-trust one can be suppressed.
                ranked = range(end) if end else range(len(rows) - 1, start - 1, -1)
                selected.extend(self._candidate(rows[i][1], anchor, side) for i in islice(ranked, k))
            removed.update(rows[i][1] for i in range(largest_prefix))
        return selected, removed

    def iter_historical_alternatives(self, groups):
        for side, anchors, alternatives in groups:
            past = [fact for fact in alternatives if fact in self.historical]
            for old in past:
                for new in anchors:
                    yield self._candidate(old, new, side)

    def topk_historical_alternatives(self, groups, k):
        selected, removed = [], set()
        for side, anchors, alternatives in groups:
            past = [fact for fact in alternatives if fact in self.historical]
            removed.update(past)
            selected.extend(self._candidate(old, new, side) for old in past[:k] for new in anchors)
        return selected, removed
