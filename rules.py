"""Simple deterministic rules for checking whether a claim is grounded in a policy."""

from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of", "from",
    "by", "with", "is", "are", "be", "can", "must", "will", "you", "your",
    "that", "this", "only", "also", "please", "note", "need",
}
DIRECTION_WORDS = {"within", "after", "before", "under", "over", "beyond", "past"}
NEGATIONS = {"not", "no", "never", "cannot", "can't", "ineligible", "without"}
BOUNDED_CUES = ("within", "up to", "before", "under", "at most")
EXCEEDED_CUES = ("after", "over", "beyond", "more than", "past")
FREE_CUES = ("for free", "free of charge", "no fee", "no charge", "waived", "free")
PAID_CUES = ("pay", "fee", "charge", "cost")

NUMBER_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(business\s+days?|days?|hours?|weeks?|months?|%|dollars?)?\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split text into clean, non-empty sentences."""
    parts = re.split(r"(?<=[.!?])\s+|\r?\n+", text.strip())
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]


def normalize_word(word: str) -> str:
    """Lightweight normalization so 'returned'/'products'/'refunds' match root forms."""
    w = word.lower()
    for suffix in ("ed", "ing", "s"):
        if len(w) > 4 and w.endswith(suffix) and not w.endswith("ss"):
            return w[: -len(suffix)]
    return w


def content_words(text: str) -> set[str]:
    """Return normalized content words, ignoring stopwords and pure cue words."""
    ignored = STOPWORDS | DIRECTION_WORDS | NEGATIONS
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {normalize_word(w) for w in words if w not in ignored}


def dice_similarity(words_a: set[str], words_b: set[str]) -> float:
    """Dice/F1 overlap similarity between two word sets (0.0 to 1.0)."""
    if not words_a or not words_b:
        return 0.0
    return (2.0 * len(words_a & words_b)) / (len(words_a) + len(words_b))


def find_best_match(
    claim_words: set[str], ref_sentences: list[str]
) -> tuple[str | None, set[str], float]:
    """Find the policy sentence with the highest token similarity to the claim."""
    best_sent, best_words, best_sim = None, set(), 0.0
    for sent in ref_sentences:
        ref_words = content_words(sent)
        sim = dice_similarity(claim_words, ref_words)
        if sim > best_sim:
            best_sent, best_words, best_sim = sent, ref_words, sim
    return best_sent, best_words, best_sim


def _find_cue(cues: tuple[str, ...], text: str) -> str | None:
    for cue in cues:
        if re.search(rf"\b{re.escape(cue)}\b", text, re.IGNORECASE):
            return cue
    return None


def _number_units(text: str) -> set[tuple[str, str]]:
    pairs = set()
    for num, unit in NUMBER_UNIT_RE.findall(text):
        clean_unit = re.sub(r"\s+", " ", unit.strip().lower()).rstrip("s")
        pairs.add((num, clean_unit))
    return pairs


def check_numbers(claim: str, reference_text: str) -> tuple[str, str] | None:
    """Flag numbers/units in the claim that never appear in the policy."""
    missing = sorted(_number_units(claim) - _number_units(reference_text))
    if not missing:
        return None
    items = ", ".join(f"'{(n + ' ' + u).strip()}'" for n, u in missing)
    return ("NUMBER_MISMATCH", f"Quantity {items} is not in the policy.")


def check_direction(claim: str, matched_sent: str | None) -> tuple[str, str] | None:
    """Flag time-window reversals like 'within 14 days' vs 'after 14 days'."""
    if not matched_sent:
        return None
    c_bound, c_over = _find_cue(BOUNDED_CUES, claim), _find_cue(EXCEEDED_CUES, claim)
    r_bound, r_over = _find_cue(BOUNDED_CUES, matched_sent), _find_cue(EXCEEDED_CUES, matched_sent)
    if c_over and r_bound:
        return ("DIRECTION_FLIP", f"Uses '{c_over}' instead of policy's '{r_bound}'.")
    if c_bound and r_over:
        return ("DIRECTION_FLIP", f"Uses '{c_bound}' instead of policy's '{r_over}'.")
    return None


def check_fee_polarity(claim: str, reference_text: str) -> tuple[str, str] | None:
    """Flag 'for free' claims when the policy requires paying a fee."""
    claim_free = _find_cue(FREE_CUES, claim)
    if not claim_free:
        return None
    policy_has_fee = any(
        _find_cue(PAID_CUES, s) and not _find_cue(FREE_CUES, s)
        for s in split_sentences(reference_text)
    )
    if policy_has_fee:
        return ("FEE_POLARITY", f"Claims '{claim_free}' but policy requires paying a fee.")
    return None


def check_negation(
    claim: str, matched_sent: str | None, overlap: int
) -> tuple[str, str] | None:
    """Flag dropped or flipped negations (e.g. 'not eligible' -> 'eligible')."""
    if not matched_sent or overlap < 2:
        return None
    c_neg = next((w for w in NEGATIONS if re.search(rf"\b{re.escape(w)}\b", claim, re.I)), None)
    r_neg = next((w for w in NEGATIONS if re.search(rf"\b{re.escape(w)}\b", matched_sent, re.I)), None)
    if r_neg and not c_neg:
        return ("NEGATION_FLIP", f"Policy negates with '{r_neg}', but claim is affirmative.")
    if c_neg and not r_neg:
        return ("NEGATION_FLIP", f"Claim negates with '{c_neg}', but policy is affirmative.")
    return None


def check_grounding(
    claim_words: set[str], matched_words: set[str], all_ref_words: set[str]
) -> tuple[str, str] | None:
    """Flag claims introducing substantial facts not mentioned in the policy."""
    if not claim_words:
        return ("UNGROUNDED_FACTS", "Claim has no verifiable content.")
    coverage = len(claim_words & all_ref_words) / len(claim_words)
    if coverage < 0.50 or len(claim_words & matched_words) < 2:
        extra = ", ".join(sorted(claim_words - all_ref_words)[:5])
        return ("UNGROUNDED_FACTS", f"Low grounding ({int(coverage * 100)}%); unmentioned: {extra}.")
    return None
