"""Descriptive outer-condition effects, computed only after all tickets freeze."""

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api


POPCOUNT = np.asarray([bin(value).count("1") for value in range(256)], dtype=np.uint8)


class ConditionAudit:
    """Accumulate standalone exclusions and additions to one frozen OR policy."""

    def __init__(self, catalog):
        self.catalog = catalog
        count = len(catalog["conditions"])
        self.raw = np.zeros(count, dtype=np.int64)
        self.additional = np.zeros(count, dtype=np.int64)
        self.raw_lost_rounds = [[] for _ in range(count)]
        self.additional_lost_rounds = [[] for _ in range(count)]
        self.rounds = []
        self.sample_candidates = 0
        self.primary_survivors = 0
        self.primary_winner_retained = 0

    def update(self, frame, winner_frame, primary_allowed, primary_winner_retained):
        number = int(frame["round"])
        if self.rounds and number != self.rounds[-1] + 1:
            raise ValueError("Condition audit requires consecutive nonduplicate outer rounds")
        count = len(frame["candidates"])
        primary_allowed = np.asarray(primary_allowed)
        if primary_allowed.shape != (count,) or primary_allowed.dtype != np.bool_:
            raise ValueError("Frozen primary survivor mask must contain one boolean per candidate")
        if winner_frame["round"] != number or len(winner_frame["candidates"]) != 1:
            raise ValueError("Winner feature frame must represent this single outer draw")
        if not isinstance(primary_winner_retained, (bool, np.bool_)):
            raise ValueError("Primary winning-combination preservation must be a boolean")
        packed = catalog_api.masks(frame, self.catalog)
        winning = (catalog_api.masks(winner_frame, self.catalog)[:, 0] & np.uint8(1)).astype(bool)
        allowed_bits = np.packbits(primary_allowed, bitorder="little")
        for start in range(0, len(packed), 512):
            end = min(start + 512, len(packed))
            batch = packed[start:end]
            self.raw[start:end] += POPCOUNT[batch].sum(axis=1, dtype=np.int64)
            extra = np.bitwise_and(batch, allowed_bits)
            self.additional[start:end] += POPCOUNT[extra].sum(axis=1, dtype=np.int64)
        for index in np.flatnonzero(winning):
            self.raw_lost_rounds[index].append(number)
            if primary_winner_retained:
                self.additional_lost_rounds[index].append(number)
        self.rounds.append(number)
        self.sample_candidates += count
        self.primary_survivors += int(primary_allowed.sum())
        self.primary_winner_retained += bool(primary_winner_retained)

    def result(self, expected_draws=30):
        if len(self.rounds) != expected_draws:
            raise ValueError("The complete declared outer window is required for a condition audit")
        return {
            "complete": True,
            "interpretation": "Retrospective descriptive effects only; not used to choose filters or rankers",
            "reference_arm": "improved_any",
            "rounds": self.rounds,
            "denominators": {
                "sample_candidates": self.sample_candidates,
                "draws": len(self.rounds),
                "primary_sample_survivors": self.primary_survivors,
                "primary_winners_retained": self.primary_winner_retained,
            },
            "additional_semantics": (
                "Condition exclusion intersect frozen improved_any survivors; OR overlap counted once"
            ),
            "sampling_scope": "Existing per-draw candidate samples, not an exact count of the full 8145060 universe",
            "conditions": [
                {
                    "condition_index": index,
                    "condition_id": condition["id"],
                    "raw_single_removed": int(self.raw[index]),
                    "additional_removed_on_selected": int(self.additional[index]),
                    "raw_winner_lost_rounds": self.raw_lost_rounds[index],
                    "additional_winner_lost_rounds": self.additional_lost_rounds[index],
                }
                for index, condition in enumerate(self.catalog["conditions"])
            ],
        }
