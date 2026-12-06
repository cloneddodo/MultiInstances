"""Ledger-recall probe: seeded prompt generation and exact-match scoring.

One item = one prompt: a synthetic weather-station observation log sized
to a context budget L, with K "LEDGER TAG-nn = value" lines planted at
increasing depths, followed by four questions answered on four numeric
lines. Ground truth is known to the harness, so scoring is exact.

The four fields (prompt labels q1..q4 are neutral on purpose):
  r05   value of the ledger tag at ~5% depth    -> retrieval, shallow
  r50   value of the ledger tag at ~50% depth   -> retrieval, middle
  r95   value of the ledger tag at ~95% depth   -> retrieval, deep
  ops   both operand values of the sum written  -> two random retrievals
  sum   value(a) + value(b) correct              -> ops + arithmetic

Per-field accuracy is therefore a depth curve. Earlier versions asked
"largest of twelve" and "which of two is larger": a 1.7B model answers
those at chance even at N=1, which leaves nothing to degrade.

The filler text is identified by VOCABULARY, which `bench run` records in
every results file. Prompts, and therefore prompt hashes and outputs, are
comparable only between runs made with the same vocabulary.
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

K_READINGS = 12
FIELDS = ("r05", "r50", "r95", "ops", "sum")
LABELS = {"r05": "q1", "r50": "q2", "r95": "q3", "ops": "q4", "sum": "q4"}
_RECALL_SLOT = {"r05": 0, "r50": 6, "r95": K_READINGS - 1}   # index into log order

VOCABULARY = "weather-station-1"   # names the filler text below; recorded in every results file

SYSTEM_PROMPT = (
    "You are auditing a weather-station observation log. Answer strictly from "
    "the log text you are given. Do not explain your answers."
)

_HEADER = (
    "Below is a weather-station observation log. Some lines are ledger entries "
    'of the form "LEDGER TAG-nn = value". Read the whole log, then answer the '
    "questions at the end.\n\n=== LOG START ===\n"
)

_UNITS = [
    "Station Alder Ridge", "Station Birch Hollow", "Station Cedar Point",
    "Station Dune Head", "Station Elm Crossing", "Station Fern Valley",
    "Station Gull Rock", "Station Heather Moor", "Station Iris Meadow",
    "Station Juniper Hill", "Station Kestrel Bay", "Station Larch Fell",
    "Station Maple Ford", "Station Nettle Bank", "Station Oak Summit",
    "Station Pine Harbour", "Station Quill Lake", "Station Rowan Pass",
    "Station Sedge Marsh", "Station Thistle Down",
]
_PARAMS = ("pressure", "temperature", "humidity", "wind speed", "rainfall", "visibility")
_UOM = {
    "pressure": "hPa", "temperature": "degC", "humidity": "%",
    "wind speed": "km/h", "rainfall": "mm", "visibility": "km",
}
_RANGES = {
    "pressure": (960.0, 1045.0), "temperature": (-25.0, 42.0),
    "humidity": (8.0, 100.0), "wind speed": (0.0, 140.0),
    "rainfall": (0.0, 85.0), "visibility": (0.1, 60.0),
}
_OPERATORS = ("R. Patel", "M. Okafor", "J. Lindqvist", "S. Nakamura",
              "A. Brennan", "L. Moreau", "D. Kowalski", "P. Mensah")
_ACTIONS = ("confirmed", "logged", "verified against the reference sensor",
            "flagged for review", "archived", "noted", "plotted",
            "cross-checked with the manual reading")


class TokenEstimator:
    """Token counting for sizing prompts.

    Modes, in order of accuracy: a HF tokenizer name (needs `transformers`);
    a chars-per-token ratio calibrated against the running server's
    /tokenize endpoint (what `bench run` does); the chars/4 fallback, which
    undercounts digit-heavy text by 30-50% on tokenisers that split digits.
    """

    def __init__(self, tokenizer: str | None = None, chars_per_token: float = 4.0,
                 overhead_tokens: int = 64):
        self.name = tokenizer
        self.chars_per_token = chars_per_token
        self.overhead_tokens = overhead_tokens   # chat template + system prompt
        self._tok = None
        if tokenizer:
            from transformers import AutoTokenizer  # optional
            self._tok = AutoTokenizer.from_pretrained(tokenizer)

    def describe(self) -> str:
        if self._tok is not None:
            return f"hf:{self.name}"
        return f"chars/{self.chars_per_token:.3f}"

    def count(self, text: str) -> int:
        if self._tok is not None:
            return len(self._tok(text, add_special_tokens=False).input_ids)
        return max(1, round(len(text) / self.chars_per_token))


@dataclass
class ProbeItem:
    item_id: str
    L: int                  # nominal context budget this item was sized for
    index: int
    readings: dict          # tag -> int value
    order: list             # tags in log order
    depth: dict             # tag -> fractional depth in the log
    recall_tags: dict       # field -> tag for r05/r50/r95
    sum_tags: list
    expected: dict          # field -> expected answer as string
    prompt: str
    est_tokens: int

    def meta(self) -> dict:
        return {
            "item_id": self.item_id, "L": self.L, "index": self.index,
            "recall_tags": self.recall_tags,
            "recall_depths": {f: self.depth[t] for f, t in self.recall_tags.items()},
            "sum_tags": self.sum_tags, "expected": self.expected,
            "est_tokens": self.est_tokens,
        }


def _questions(t05: str, t50: str, t95: str, a: str, b: str) -> str:
    return (
        "=== LOG END ===\n\n"
        "Questions:\n"
        f"1. q1: What is the value of {t05}?\n"
        f"2. q2: What is the value of {t50}?\n"
        f"3. q3: What is the value of {t95}?\n"
        f"4. q4: What is the value of {a} plus the value of {b}?\n\n"
        "Answer with exactly four lines and nothing else, digits only:\n"
        "q1: <number>\n"
        "q2: <number>\n"
        "q3: <number>\n"
        "q4: <number> + <number> = <number>\n"
    )


def _log_line(rng: random.Random, minute: int) -> str:
    hh, mm = divmod(minute % 1440, 60)
    param = rng.choice(_PARAMS)
    lo, hi = _RANGES[param]
    return (f"{hh:02d}:{mm:02d} {rng.choice(_UNITS)} {param} "
            f"{rng.uniform(lo, hi):.1f} {_UOM[param]} - "
            f"{rng.choice(_OPERATORS)} {rng.choice(_ACTIONS)}.")


def make_item(seed: int, L: int, index: int, est: TokenEstimator | None = None,
              prompt_tokens: int | None = None) -> ProbeItem:
    """Deterministic in (seed, L, index) for a given estimator.

    `L` is the nominal context budget recorded on the item; the prompt is
    sized to `prompt_tokens` if given (L minus the answer reserve), else L.
    """
    est = est or TokenEstimator()
    target = prompt_tokens if prompt_tokens is not None else L
    rng = random.Random(f"ledger:{seed}:{L}:{index}")

    tags = [f"TAG-{i:02d}" for i in range(1, K_READINGS + 1)]
    values = rng.sample(range(10000, 100000), K_READINGS)
    readings = dict(zip(tags, values))
    order = tags[:]
    rng.shuffle(order)
    depth = {t: round(0.05 + 0.90 * i / (K_READINGS - 1), 3)
             for i, t in enumerate(order)}

    overhead = (est.count(_HEADER)
                + est.count(_questions(*["TAG-01"] * 5))
                + K_READINGS * est.count("LEDGER TAG-01 = 12345\n"))
    budget = max(200, target - overhead)

    lines: list[str] = []
    total = 0
    minute = rng.randrange(0, 1440)
    while total < budget:
        line = _log_line(rng, minute)
        minute += rng.randrange(1, 7)
        lines.append(line)
        total += est.count(line + "\n")

    n = len(lines)
    for i in range(K_READINGS - 1, -1, -1):   # deepest first keeps indices valid
        t = order[i]
        lines.insert(int(depth[t] * n), f"LEDGER {t} = {readings[t]}")

    recall_tags = {f: order[slot] for f, slot in _RECALL_SLOT.items()}
    a, b = rng.sample(order, 2)
    expected = {f: str(readings[t]) for f, t in recall_tags.items()}
    expected["ops"] = f"{readings[a]} + {readings[b]}"
    expected["sum"] = str(readings[a] + readings[b])
    prompt = (_HEADER + "\n".join(lines) + "\n"
              + _questions(recall_tags["r05"], recall_tags["r50"],
                           recall_tags["r95"], a, b))
    item_id = hashlib.sha1(f"{seed}:{L}:{index}".encode()).hexdigest()[:10]
    return ProbeItem(item_id, L, index, readings, order, depth, recall_tags,
                     [a, b], expected, prompt, est.count(prompt))


_LINE = re.compile(r"^\s*(q[1-4])\s*[:=]\s*(.+?)\s*$", re.I | re.M)
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def score(item: ProbeItem, text: str) -> dict:
    """field -> True (exact match) / False (wrong) / None (line absent).

    r05/r50/r95/sum take the last number on their line (models write
    "a + b = c"); ops is True when both operand values appear on the q4
    line, so operand retrieval and arithmetic are scored separately."""
    found = {k.lower(): v for k, v in _LINE.findall(text or "")}
    out = {}
    for f in FIELDS:
        v = found.get(LABELS[f])
        if v is None:
            out[f] = None
            continue
        nums = [float(x) for x in _NUM.findall(v.replace(",", ""))]
        if f == "ops":
            a, b = item.sum_tags
            out[f] = (float(item.readings[a]) in nums) and (float(item.readings[b]) in nums)
        else:
            out[f] = bool(nums) and nums[-1] == float(item.expected[f])
    return out
