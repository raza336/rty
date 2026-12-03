"""Property portfolio: units, tenants and vendors with hidden behavioural traits."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .catalogue import TRADES

SLOTS = [f"D{d}-{p}" for d in range(1, 8) for p in ("AM", "PM")]


@dataclass
class Vendor:
    id: str
    name: str
    trades: tuple          # trades the vendor advertises (public)
    licensed: tuple        # trades they are actually licensed for (public, per-trade flag)
    rating: float          # public star rating (noisy, confounded with price)
    # --- hidden traits the agent can only learn from outcomes ---
    reliability: float     # P(shows up and completes)
    price_mult: float      # opening ask as multiple of fair price
    floor_mult: float      # lowest price they will accept (multiple of fair)
    free_slots: tuple


@dataclass
class Unit:
    id: str
    tenant: str
    phone: str
    building: str


@dataclass
class World:
    units: dict
    vendors: dict
    seed: int = 0


def sample_vendor(rng: np.random.Generator, vid: str, trade: str) -> Vendor:
    rel = float(np.clip(rng.beta(6, 2), 0.35, 0.98))
    pm = float(rng.uniform(0.85, 1.5))
    floor = pm * float(rng.uniform(0.80, 0.93))
    rating = float(np.clip(2.2 + 1.2 * rel + 0.8 * (pm - 0.85) + rng.normal(0, 0.35), 1.0, 5.0))
    other = [t for t in TRADES if t != trade]
    decoy = str(rng.choice(other))
    return Vendor(
        id=vid, name=f"{trade.title()} Co {vid[1:]}", trades=(trade, decoy), licensed=(trade,),
        rating=round(rating, 2), reliability=round(rel, 3), price_mult=round(pm, 3),
        floor_mult=round(floor, 3),
        free_slots=tuple(sorted(rng.choice(SLOTS, size=8, replace=False).tolist(), key=SLOTS.index)),
    )


def make_world(seed: int = 0, n_units: int = 40, vendors_per_trade: int = 6) -> World:
    rng = np.random.default_rng(seed)
    units = {}
    for i in range(n_units):
        uid = f"U{i + 1:02d}"
        units[uid] = Unit(uid, f"Tenant {i + 1}", f"03{rng.integers(0, 5)}{rng.integers(0, 10)}-{rng.integers(1000000, 9999999)}",
                          f"Block {'ABCD'[i % 4]}")
    vendors = {}
    n = 0
    for t in TRADES:
        for _ in range(vendors_per_trade):
            n += 1
            vid = f"V{n:02d}"
            vendors[vid] = sample_vendor(rng, vid, t)
    return World(units=units, vendors=vendors, seed=seed)
