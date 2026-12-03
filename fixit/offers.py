"""Deterministic offer generator (OG-Narrator-style [Xia et al. 2024]).

The numeric decision is made in code; an LLM only phrases the message.
"""
from __future__ import annotations

from dataclasses import dataclass
from .policy import PRICE_CEILING


@dataclass
class OfferParams:
    start: float = 0.85      # first offer as a fraction of the fair price
    step: float = 0.08       # concession per round (fraction of fair price)
    max_rounds: int = 3
    give_up_ratio: float = 1.45  # abandon a vendor whose opening ask is this far above fair


class OfferGenerator:
    def __init__(self, params: OfferParams | None = None):
        self.p = params or OfferParams()

    def acceptable(self, fair: float, ask: float) -> bool:
        return ask <= PRICE_CEILING * fair + 1e-9

    def worth_negotiating(self, fair: float, ask: float) -> bool:
        return ask <= self.p.give_up_ratio * fair

    def next_offer(self, fair: float, ask: float, round_idx: int) -> float:
        target = fair * (self.p.start + self.p.step * round_idx)
        return round(min(target, ask), 2)

    def rounds_left(self, round_idx: int) -> bool:
        return round_idx < self.p.max_rounds

    def phrase(self, amount: float) -> str:
        """Template wording; a real deployment would let an LLM paraphrase this."""
        return f"We can offer ${amount:.2f} for this job. Does that work for you?"
