"""Vendor learning: Thompson-sampling model of reliability and price level.

State per vendor: Beta posterior over P(show up) and a shrunk running mean of
(price paid or quoted) / fair price. Learned only from observed outcomes.
"""
from __future__ import annotations

import numpy as np


class VendorBandit:
    def __init__(self, vendor_ids, seed: int = 0, price_weight: float = 0.3,
                 prior_show=(2.0, 1.0), prior_ratio: float = 1.2, prior_ratio_n: float = 1.0):
        self.rng = np.random.default_rng(seed)
        self.w = price_weight
        self.a = {v: prior_show[0] for v in vendor_ids}
        self.b = {v: prior_show[1] for v in vendor_ids}
        self.rsum = {v: prior_ratio * prior_ratio_n for v in vendor_ids}
        self.rn = {v: prior_ratio_n for v in vendor_ids}

    def update_show(self, vid: str, showed: bool):
        if showed:
            self.a[vid] += 1
        else:
            self.b[vid] += 1

    def update_ratio(self, vid: str, ratio: float):
        self.rsum[vid] += ratio
        self.rn[vid] += 1

    def observe_env(self, env):
        """Ingest what an episode revealed (quotes seen, show-ups)."""
        for vid, r in env.quote_history:
            self.update_ratio(vid, r)
        for h in env.history:
            self.update_show(h["vendor"], h["showed"])

    def mean_show(self, vid):
        return self.a[vid] / (self.a[vid] + self.b[vid])

    def mean_ratio(self, vid):
        return self.rsum[vid] / self.rn[vid]

    def score(self, vid, sample=True):
        p = self.rng.beta(self.a[vid], self.b[vid]) if sample else self.mean_show(vid)
        return p - self.w * (self.mean_ratio(vid) - 1.0)

    def rank(self, vids, sample=True):
        sc = {v: self.score(v, sample) for v in vids}
        return sorted(vids, key=lambda v: -sc[v])
