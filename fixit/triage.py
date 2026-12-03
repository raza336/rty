"""Triage classifier: tenant text -> (trade, urgency). Trained on synthetic phrasings.

Train on phrase set A, test on held-out phrase set B and a hand-written hard set.
"""
from __future__ import annotations

import pickle
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .catalogue import FAULTS, FAULT_IDS

PREFIX = ["", "hi, ", "hello, ", "hey team, ", "good morning. ", "please help: ", "URGENT: "]
SUFFIX = ["", " please send someone.", " can you sort this out?", " thanks.", " when can you come?", " it is getting worse."]


def typo(s: str, rng, p=0.04) -> str:
    out = []
    for ch in s:
        r = rng.random()
        if ch.isalpha() and r < p / 2:
            continue
        out.append(ch)
        if ch.isalpha() and r > 1 - p / 2:
            out.append(ch)
    return "".join(out)


def make_dataset(phrase_set: str, n_per_fault: int, seed: int, noise: bool = True, include_vague: bool = False):
    rng = np.random.default_rng(seed)
    X, trade, urg, fid = [], [], [], []
    for f in FAULT_IDS:
        spec = FAULTS[f]
        pool = list(spec[phrase_set]) + ([spec["vague"]] if (include_vague and spec["vague"]) else [])
        for _ in range(n_per_fault):
            s = f"{rng.choice(PREFIX)}{rng.choice(pool)}.{rng.choice(SUFFIX)}"
            if noise:
                s = typo(s, rng)
            X.append(s.strip())
            trade.append(spec["trade"]); urg.append(spec["urgency"]); fid.append(f)
    return X, trade, urg, fid


# Hand-written messages in a different register from both catalogue sets (out-of-distribution).
HARD_SET = [
    ("my kitchen mixer tap just keeps dripping drip drip", "plumbing", "routine"),
    ("the basin won't empty, smells awful", "plumbing", "routine"),
    ("water everywhere!! pipe under the bathroom sink popped off", "plumbing", "emergency"),
    ("shower only runs cold now", "plumbing", "urgent"),
    ("loo overflowing onto the bathroom floor", "plumbing", "urgent"),
    ("two sockets in the study have no power", "electrical", "routine"),
    ("plug socket made a bang, black marks and a smell of burning plastic", "electrical", "emergency"),
    ("whole kitchen loses power when the toaster and kettle are both on", "electrical", "urgent"),
    ("the hall light strobes", "electrical", "routine"),
    ("AC is on but the flat is stifling", "hvac", "urgent"),
    ("no warmth at all from the radiators, it is winter", "hvac", "urgent"),
    ("I think the cooker is leaking gas, can smell it from the hallway", "hvac", "emergency"),
    ("thermostat stuck on a weird number", "hvac", "routine"),
    ("fridge feels warm and the ice cream has melted", "appliance", "urgent"),
    ("dishwasher leaves a puddle on the tiles", "appliance", "routine"),
    ("microwave oven sparks inside and stopped heating", "appliance", "urgent"),
    ("saw roaches again behind the bin", "pest", "routine"),
    ("mice in the cupboard chewing the packets", "pest", "urgent"),
    ("I'm locked out, keys are inside", "locksmith", "urgent"),
    ("front door will not lock anymore", "locksmith", "urgent"),
    ("ceiling paint is falling in flakes onto my bed", "general", "routine"),
    ("balcony door handle came off in my hand", "general", "routine"),
    ("the window latch is broken and the window will not shut", "general", "routine"),
    ("smell of gas in the stairwell near our meter", "hvac", "emergency"),
    ("sink pipe split and the cupboard is flooded", "plumbing", "emergency"),
]


_NLP = None


def _nlp():
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_md", disable=["parser", "ner"])
    return _NLP


class SpacyVectors(BaseEstimator, TransformerMixin):
    """Mean word vector (spaCy en_core_web_md, 300-d) so unseen synonyms land near seen ones."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        nlp = _nlp()
        return np.vstack([d.vector for d in nlp.pipe(X)]) * self.scale / 5.0


class TriageModel:
    """mode: 'tfidf' (lexical only) or 'tfidf+vec' (lexical + pretrained word vectors)."""

    def __init__(self, C: float = 10.0, mode: str = "tfidf+vec"):
        self.mode = mode

        def vec():
            parts = [TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True),
                     TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)]
            if mode == "tfidf+vec":
                parts.append(SpacyVectors())
            return make_union(*parts)
        self.trade = make_pipeline(vec(), LogisticRegression(C=C, max_iter=3000))
        self.urg = make_pipeline(vec(), LogisticRegression(C=C, max_iter=3000))

    def fit(self, X, trade, urg):
        self.trade.fit(X, trade)
        self.urg.fit(X, urg)
        return self

    def predict(self, text: str) -> dict:
        pt = self.trade.predict_proba([text])[0]
        pu = self.urg.predict_proba([text])[0]
        return dict(trade=str(self.trade.classes_[pt.argmax()]), trade_conf=float(pt.max()),
                    urgency=str(self.urg.classes_[pu.argmax()]), urgency_conf=float(pu.max()))

    def predict_batch(self, X):
        return list(self.trade.predict(X)), list(self.urg.predict(X))

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


TRADE_KEYWORDS = {
    "plumbing": ["tap", "faucet", "leak", "pipe", "drain", "toilet", "sink", "water", "shower", "loo", "basin"],
    "electrical": ["outlet", "socket", "power", "breaker", "fuse", "light", "plug", "switch", "spark"],
    "hvac": ["ac ", "air condition", "heater", "heating", "radiator", "furnace", "thermostat", "gas", "boiler"],
    "appliance": ["fridge", "refrigerator", "washer", "washing", "oven", "stove", "freezer", "dishwasher", "microwave"],
    "pest": ["cockroach", "roach", "rat", "mouse", "mice", "bug", "insect", "rodent"],
    "locksmith": ["lock", "key", "locked"],
    "general": ["paint", "plaster", "door", "window", "hinge", "wall", "ceiling"],
}
URGENT_KW = ["gas", "flood", "burst", "spark", "smoke", "burning", "scorch", "sulphur", "rotten egg", "gushing", "pouring"]


def keyword_baseline(text: str):
    t = text.lower() + " "
    best, bn = "general", 0
    for tr, kws in TRADE_KEYWORDS.items():
        n = sum(k in t for k in kws)
        if n > bn:
            best, bn = tr, n
    urg = "emergency" if any(k in t for k in URGENT_KW) else "routine"
    return best, urg
