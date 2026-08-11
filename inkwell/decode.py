"""Match reconstructed pen paths against prototypes, then against a lexicon.

Two stages. The first compares one character's feature sequence to every
plausible prototype with dynamic time warping, which handles the fact that
nobody writes the same letter at the same speed twice. The second takes the
ranked per-character candidates and finds the word that best explains the whole
sequence, because letter-level evidence alone is not good enough to be useful --
an ambiguous first letter is usually resolved by the fourth.

DTW rather than a learned model is a deliberate scope choice. It needs no
training data, it degrades understandably, and enrolling a new user is a matter
of storing their strokes. It is also the ceiling on how good this can get: a
trained sequence model would beat it substantially given the data to fit one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .templates import TemplateSet

#: Sakoe-Chiba band as a fraction of sequence length. Constrains how far the
#: warp may stray from the diagonal, which both speeds up the search and stops
#: pathological alignments that match a whole letter to one point.
DEFAULT_BAND = 0.22

#: Cost charged per character for a word not in the lexicon, in the same units
#: as the DTW distance. Set so that a confidently-matched out-of-vocabulary word
#: still beats a badly-matched in-vocabulary one -- people write names and
#: identifiers constantly and a decoder that cannot emit them is useless.
OOV_PENALTY = 0.55


def dtw_distance(a: np.ndarray, b: np.ndarray, band: float = DEFAULT_BAND) -> float:
    """Band-constrained DTW between two feature sequences.

    Returns the accumulated cost divided by the alignment path length, so that
    sequences of different lengths are comparable. Infinite when the band makes
    an alignment impossible, which happens when the lengths differ wildly -- the
    caller reads that as "not this letter".
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return math.inf

    width = max(int(round(band * max(n, m))), abs(n - m) + 1)

    prev = np.full(m + 1, np.inf)
    prev[0] = 0.0

    for i in range(1, n + 1):
        curr = np.full(m + 1, np.inf)
        lo = max(1, i - width)
        hi = min(m, i + width)
        if lo > hi:
            return math.inf

        # Local cost of a[i-1] against the admissible span of b.
        diff = b[lo - 1 : hi] - a[i - 1]
        local = np.sqrt(np.einsum("ij,ij->i", diff, diff))

        # Sequential because each cell depends on the one to its left.
        for offset, j in enumerate(range(lo, hi + 1)):
            best = min(prev[j], prev[j - 1], curr[j - 1])
            curr[j] = local[offset] + best

        prev = curr

    total = prev[m]
    if not np.isfinite(total):
        return math.inf
    return float(total / (n + m))


@dataclass(frozen=True)
class CharCandidate:
    label: str
    cost: float


class CharacterMatcher:
    """Ranks prototypes against one character's features."""

    def __init__(self, templates: TemplateSet, band: float = DEFAULT_BAND) -> None:
        self.templates = templates
        self.band = band

    def rank(
        self,
        features: np.ndarray,
        n_strokes: int,
        top_k: int = 5,
        stroke_tolerance: int = 1,
    ) -> list[CharCandidate]:
        """Best ``top_k`` labels for this character, cheapest cost first.

        Falls back to the whole prototype set when the stroke-count prefilter
        leaves nothing -- a writer who joins every letter would otherwise get an
        empty candidate list and no output at all.
        """
        if features.shape[0] == 0:
            return []

        pool = self.templates.by_stroke_count(n_strokes, stroke_tolerance)
        if not pool:
            pool = self.templates.templates

        best: dict[str, float] = {}
        for template in pool:
            cost = dtw_distance(features, template.features, self.band)
            if not math.isfinite(cost):
                continue
            if cost < best.get(template.label, math.inf):
                best[template.label] = cost

        ranked = sorted(best.items(), key=lambda kv: kv[1])
        return [CharCandidate(label=lab, cost=c) for lab, c in ranked[:top_k]]


class Lexicon:
    """Prefix-trie word list with optional unigram log-priors."""

    __slots__ = ("_children", "_terminal", "_logprior", "_size")

    def __init__(self, words: list[str] | None = None, priors: dict[str, float] | None = None) -> None:
        self._children: dict[str, Lexicon] = {}
        self._terminal = False
        self._logprior = 0.0
        self._size = 0
        for word in words or []:
            self.add(word, (priors or {}).get(word, 0.0))

    def __len__(self) -> int:
        return self._size

    def add(self, word: str, logprior: float = 0.0) -> None:
        node = self
        node._size += 1
        for ch in word.lower():
            nxt = node._children.get(ch)
            if nxt is None:
                nxt = Lexicon()
                node._children[ch] = nxt
            node = nxt
            node._size += 1
        node._terminal = True
        node._logprior = logprior

    def walk(self, ch: str) -> Lexicon | None:
        return self._children.get(ch)

    @property
    def is_word(self) -> bool:
        return self._terminal

    @property
    def logprior(self) -> float:
        return self._logprior


@dataclass(frozen=True)
class WordHypothesis:
    text: str
    cost: float
    in_lexicon: bool


@dataclass
class _Beam:
    text: str
    cost: float
    node: Lexicon | None  # None once the hypothesis has left the lexicon


def decode_word(
    char_candidates: list[list[CharCandidate]],
    lexicon: Lexicon | None = None,
    beam_width: int = 12,
    oov_penalty: float = OOV_PENALTY,
) -> list[WordHypothesis]:
    """Beam search over per-character candidates, constrained by the lexicon.

    Hypotheses that fall off the trie are kept rather than pruned, carrying a
    per-character penalty. That is what lets an unknown word through while still
    preferring a real one when the evidence is close.
    """
    if not char_candidates:
        return []

    beams = [_Beam(text="", cost=0.0, node=lexicon)]

    for candidates in char_candidates:
        if not candidates:
            continue

        nxt: list[_Beam] = []
        for beam in beams:
            for cand in candidates:
                node = beam.node.walk(cand.label) if beam.node is not None else None
                penalty = 0.0 if node is not None else oov_penalty
                nxt.append(
                    _Beam(
                        text=beam.text + cand.label,
                        cost=beam.cost + cand.cost + penalty,
                        node=node,
                    )
                )

        nxt.sort(key=lambda b: b.cost)
        beams = nxt[:beam_width]

    results = []
    for beam in beams:
        complete = beam.node is not None and beam.node.is_word
        cost = beam.cost - (beam.node.logprior if complete else 0.0)
        results.append(WordHypothesis(text=beam.text, cost=cost, in_lexicon=complete))

    results.sort(key=lambda h: h.cost)
    return results


DEFAULT_WORDS = """
the be to of and a in that have it for not on with he as you do at this but his
by from they we say her she or an will my one all would there their what so up
out if about who get which go me when make can like time no just him know take
people into year your good some could them see other than then now look only
come its over think also back after use two how our work first well way even
new want because any these give day most us is are was were been has had said
each write word number water part place made live where after little only round
man year came show every under name very through form much line right too mean
old any same tell boy follow before move need land here must big high such
""".split()


def default_lexicon() -> Lexicon:
    """Small high-frequency word list.

    Deliberately tiny. A real deployment wants a full dictionary plus whatever
    vocabulary the target application implies -- writing into a code editor and
    writing into a messaging app need different word lists, and the injector
    already knows which application has focus.
    """
    lex = Lexicon()
    total = len(DEFAULT_WORDS)
    for rank, word in enumerate(DEFAULT_WORDS):
        # Crude Zipf-ish prior; enough to break ties between equal-cost matches.
        lex.add(word, logprior=0.35 * math.log((total - rank) / total + 1e-6))
    return lex


#: Most strokes one character may claim during segmentation search. Three covers
#: k and m; four leaves room for a writer who breaks a letter mid-stroke.
MAX_STROKES_PER_CHAR = 4


def decode_segmented(
    build_features,
    n_strokes: int,
    matcher: CharacterMatcher,
    lexicon: Lexicon | None = None,
    max_strokes_per_char: int = MAX_STROKES_PER_CHAR,
    beam_width: int = 10,
    oov_penalty: float = OOV_PENALTY,
) -> list[WordHypothesis]:
    """Decode a word without trusting the character boundaries.

    :func:`decode_word` takes the segmentation as given and only chooses labels.
    That is fine for a writer who lifts cleanly between letters and wrong for
    everyone else: the pause between two joined letters is indistinguishable
    from a pause inside one letter, so a gap-based segmenter reads ``the`` as a
    single three-stroke character and there is no label that fits.

    This searches segmentation and labelling together. The state is how many
    strokes have been consumed; each move claims the next one to
    ``max_strokes_per_char`` strokes as one character and pays what the matcher
    charges for the best label over that span. The lexicon prunes the search
    rather than merely rescoring the end of it, which is what makes the whole
    thing affordable -- a partial hypothesis that is not a prefix of any word
    still survives, but carries the out-of-vocabulary penalty and rarely stays
    on the beam.

    ``build_features(i, j)`` must return the feature block for strokes ``i:j``,
    or an empty array when that span cannot be reconstructed. It is called
    O(n * max_strokes_per_char) times, so the caller should cache if
    reconstruction is expensive.
    """
    if n_strokes <= 0:
        return []

    # beams[i] = hypotheses having consumed exactly i strokes.
    beams: list[list[_Beam]] = [[] for _ in range(n_strokes + 1)]
    beams[0] = [_Beam(text="", cost=0.0, node=lexicon)]

    for i in range(n_strokes):
        if not beams[i]:
            continue

        for span in range(1, min(max_strokes_per_char, n_strokes - i) + 1):
            features = build_features(i, i + span)
            if features is None or features.shape[0] == 0:
                continue

            candidates = matcher.rank(features, span, top_k=4)
            if not candidates:
                continue

            # Charge per stroke consumed, not per character emitted. Summing a
            # flat per-character cost makes a segmentation look cheaper simply
            # for producing fewer characters, because it pays fewer terms --
            # which drives the search straight to the coarsest split available
            # and turns "look" into three merged blobs. Weighting by span means
            # every path across the same strokes pays over the same total, so
            # they are actually comparable.
            for beam in beams[i]:
                for cand in candidates:
                    node = beam.node.walk(cand.label) if beam.node is not None else None
                    penalty = 0.0 if node is not None else oov_penalty
                    beams[i + span].append(
                        _Beam(
                            text=beam.text + cand.label,
                            cost=beam.cost + (cand.cost + penalty) * span,
                            node=node,
                        )
                    )

        # Prune every index this step could have written to, not just the next
        # one, or a long span pushes an unbounded list onto a far index.
        for j in range(i + 1, min(i + max_strokes_per_char, n_strokes) + 1):
            if beams[j]:
                beams[j].sort(key=lambda b: b.cost)
                del beams[j][beam_width:]

    final = beams[n_strokes]
    if not final:
        return []

    results = []
    for beam in final:
        complete = beam.node is not None and beam.node.is_word
        # Report mean cost per stroke, so a caller can compare words of
        # different lengths and so the figure means the same thing as the
        # per-character costs decode_word returns.
        cost = beam.cost / n_strokes - (beam.node.logprior if complete else 0.0)
        results.append(WordHypothesis(text=beam.text, cost=cost, in_lexicon=complete))

    results.sort(key=lambda h: h.cost)
    return results[:beam_width]
