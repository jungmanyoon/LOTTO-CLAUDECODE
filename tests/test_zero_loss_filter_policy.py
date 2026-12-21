"""Zero-loss eligibility, maximal OR union, causal evidence and contributions."""

import copy
import itertools

import numpy as np
import pytest

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.zero_loss_filter_policy import contributions, policy_masks, select_zero_loss


DIGEST = "a" * 64


def clause(identifier, feature="x", op="eq", value=0, count=0, opportunities=5, context=None, families=None):
    return {
        "id": identifier,
        "feature": feature,
        "op": op,
        "value": value,
        "context": context,
        "train_until": 5,
        "history_count": 5,
        "history_sha256": DIGEST,
        "historical_count": count,
        "opportunities": opportunities,
        "percent": 100 * count / opportunities if opportunities else None,
        "evidence": "observed_history" if opportunities else "unknown_opportunity",
        "aliases": [feature, f"original_{feature}"],
        "source_families": families or [f"family_{feature}"],
    }


def catalog(clauses=None):
    clauses = (
        [
            clause("x_zero", families=["family_x", "family_alias"]),
            clause("x_observed", value=2, count=1),
            clause("x_unknown", value=3, opportunities=0),
            clause("y_zero", feature="y", op="ge", value=2),
        ]
        if clauses is None
        else clauses
    )
    families = sorted({family for row in clauses for family in row["source_families"]} | {"family_unused"})
    features = sorted({row["feature"] for row in clauses} | {"unused"})
    return {
        "train_until": 5,
        "round_num": 6,
        "history_count": 5,
        "history_sha256": DIGEST,
        "conditions": clauses,
        "counts": {"conditions": len(clauses), "source_families": len(families)},
        "aliases": {name: [name, f"original_{name}"] for name in features},
        "family_ledger": [
            {
                "source_family": name,
                "raw_features": sorted(
                    {alias for row in clauses if name in row["source_families"] for alias in row["aliases"]}
                )
                or ["unused"],
                "canonical_features": sorted({row["feature"] for row in clauses if name in row["source_families"]})
                or ["unused"],
                "condition_count": sum(name in row["source_families"] for row in clauses),
                "all_features_accounted_for": True,
            }
            for name in families
        ],
    }


def frame(count=17):
    return {
        "round": 6,
        "round_num": 6,
        "train_until": 5,
        "history_sha256": DIGEST,
        "candidate_count": count,
        "values": {"x": np.arange(count) % 6, "y": np.arange(count) % 3},
        "availability": {"x": True, "y": True},
        "current_runs": {"x": [0, 2], "y": [1, 1]},
    }


def test_select_all_known_zero_conditions_and_preserve_aliases_without_input_mutation():
    source = catalog()
    before = copy.deepcopy(source)
    policy = select_zero_loss(source)
    assert policy["condition_ids"] == ["x_zero", "y_zero"]
    assert policy["counts"] == {
        "conditions_total": 4,
        "selected": 2,
        "rejected_observed": 1,
        "rejected_unknown": 1,
        "source_families": 4,
        "selected_source_families": 3,
    }
    assert policy["future_preservation_guaranteed"] is False
    assert policy["aliases"] == source["aliases"]
    family_rows = {row["source_family"]: row for row in policy["families"]}
    assert family_rows["family_alias"]["selected_condition_ids"] == ["x_zero"]
    assert family_rows["family_x"]["selected_condition_ids"] == ["x_zero"]
    assert family_rows["family_unused"]["selected_condition_count"] == 0
    assert policy["clauses"] == [source["conditions"][0], source["conditions"][3]]
    policy["clauses"][0]["aliases"].append("changed")
    policy["families"][0]["raw_features"].append("changed")
    assert source == before


def test_one_observed_opportunity_is_eligible_and_zero_is_unknown():
    policy = select_zero_loss(catalog([clause("known", opportunities=1), clause("unknown", value=1, opportunities=0)]))
    assert policy["condition_ids"] == ["known"]
    assert policy["counts"]["rejected_unknown"] == 1


@pytest.mark.parametrize("seed", range(8))
def test_all_eligible_union_is_exact_maximum_over_every_feasible_subset(seed):
    rng = np.random.default_rng(seed)
    candidate_masks = rng.integers(0, 2, size=(7, 13), dtype=np.uint8).astype(bool)
    winner_masks = rng.integers(0, 2, size=(7, 5), dtype=np.uint8).astype(bool)
    winner_masks[:3] = False
    source = catalog([clause(str(i), value=i, count=int(row.sum())) for i, row in enumerate(winner_masks)])
    selected = [int(identifier) for identifier in select_zero_loss(source)["condition_ids"]]
    maximum = candidate_masks[selected].any(axis=0)
    best = 0
    for bits in itertools.product((False, True), repeat=7):
        included = np.asarray(bits)
        if winner_masks[included].any():
            continue
        excluded = candidate_masks[included].any(axis=0)
        assert not np.any(excluded & ~maximum)
        best = max(best, int(excluded.sum()))
    assert int(maximum.sum()) == best
    assert not winner_masks[selected].any()


@pytest.mark.parametrize(
    "field,value",
    [
        ("historical_count", -1),
        ("historical_count", 1.0),
        ("opportunities", True),
        ("opportunities", -1),
        ("opportunities", 6),
        ("history_count", 4),
        ("train_until", 4),
        ("history_sha256", "b" * 64),
        ("percent", 1),
        ("percent", float("nan")),
        ("percent", float("inf")),
        ("percent", False),
        ("evidence", "unknown_opportunity"),
        ("feature", ""),
        ("op", "bad"),
        ("value", float("nan")),
        ("value", True),
        ("aliases", []),
        ("source_families", ["missing"]),
        ("context", {}),
        ("id", ""),
    ],
)
def test_reject_invalid_or_inconsistent_condition_evidence(field, value):
    source = catalog()
    source["conditions"][0][field] = value
    with pytest.raises(ValueError):
        select_zero_loss(source)


@pytest.mark.parametrize("field,value", [("percent", 0.0), ("evidence", "observed_history"), ("historical_count", 1)])
def test_unknown_opportunities_cannot_masquerade_as_observed_zero(field, value):
    source = catalog([clause("unknown", opportunities=0)])
    source["conditions"][0][field] = value
    with pytest.raises(ValueError):
        select_zero_loss(source)


@pytest.mark.parametrize("kind", ["same_id", "same_semantics", "alias_duplicate", "family_duplicate"])
def test_duplicate_condition_or_provenance_is_rejected(kind):
    rows = [clause("a"), clause("b", value=1)]
    if kind == "same_id":
        rows[1]["id"] = "a"
    elif kind == "same_semantics":
        rows[1]["value"] = 0
    elif kind == "alias_duplicate":
        rows[0]["aliases"].append("x")
    else:
        rows[0]["source_families"].append("family_x")
    with pytest.raises(ValueError):
        select_zero_loss(catalog(rows))


@pytest.mark.parametrize(
    "field,value",
    [
        ("train_until", True),
        ("round_num", 7),
        ("history_count", 6),
        ("history_sha256", "incorrect"),
        ("history_sha256", "A" * 64),
        ("conditions", None),
        ("counts", None),
        ("family_ledger", None),
        ("aliases", None),
    ],
)
def test_invalid_catalogue_metadata_is_rejected(field, value):
    source = catalog()
    source[field] = value
    with pytest.raises(ValueError):
        select_zero_loss(source)


@pytest.mark.parametrize(
    "kind",
    [
        "conditions_count",
        "family_count",
        "ledger_count",
        "ledger_duplicate",
        "ledger_not_dict",
        "ledger_features",
        "alias_mismatch",
        "condition_not_dict",
    ],
)
def test_incomplete_or_inconsistent_inventory_is_rejected(kind):
    source = catalog()
    if kind == "conditions_count":
        source["counts"]["conditions"] -= 1
    elif kind == "family_count":
        source["counts"]["source_families"] -= 1
    elif kind == "ledger_count":
        source["family_ledger"][0]["condition_count"] += 1
    elif kind == "ledger_duplicate":
        source["family_ledger"].append(copy.deepcopy(source["family_ledger"][0]))
    elif kind == "ledger_not_dict":
        source["family_ledger"][0] = None
    elif kind == "ledger_features":
        source["family_ledger"][0]["canonical_features"] = ["wrong"]
    elif kind == "alias_mismatch":
        source["aliases"]["x"] = ["x"]
    else:
        source["conditions"][0] = None
    with pytest.raises(ValueError):
        select_zero_loss(source)


def test_non_dictionary_catalogue_is_rejected():
    with pytest.raises(ValueError):
        select_zero_loss(None)


def test_policy_masks_match_independent_predicates_union_and_zero_padding():
    policy = select_zero_loss(catalog())
    sample = frame()
    original = copy.deepcopy(sample)
    packed, joint = policy_masks(sample, policy)
    expected = np.asarray([sample["values"]["x"] == 0, sample["values"]["y"] >= 2])
    assert packed.dtype == joint.dtype == np.uint8
    assert packed.shape == (2, 3) and joint.shape == (3,)
    assert np.array_equal(np.unpackbits(packed, axis=1, bitorder="little")[:, :17], expected)
    assert np.array_equal(np.unpackbits(joint, bitorder="little")[:17], expected.any(axis=0))
    assert not (packed[:, -1] & 254).any() and not (joint[-1] & 254)
    assert np.array_equal(sample["values"]["x"], original["values"]["x"])
    # The same alias clause is listed in two families but contributes only once.
    assert len(packed) == 2


def test_exact_run_requires_matching_known_context_and_handles_unavailable_features():
    repeat = clause("repeat", context={"kind": "exact_run", "value": 0, "length": 2}, opportunities=1)
    policy = select_zero_loss(catalog([repeat]))
    sample = frame()
    assert policy_masks(sample, policy)[1].any()
    sample["current_runs"]["x"] = [0, 3]
    assert not policy_masks(sample, policy)[1].any()
    sample["current_runs"]["x"] = [None, 0]
    assert not policy_masks(sample, policy)[1].any()
    sample["current_runs"]["x"] = [0, 2]
    sample["availability"]["x"] = False
    assert not policy_masks(sample, policy)[1].any()


def test_empty_selection_empty_catalogue_and_zero_candidates_are_valid():
    for source in (catalog([]), catalog([clause("observed", count=1)])):
        policy = select_zero_loss(source)
        packed, joint = policy_masks(frame(), policy)
        assert packed.shape == (0, 3) and joint.tolist() == [0, 0, 0]
        assert contributions(packed) == []
    packed, joint = policy_masks(frame(0), select_zero_loss(catalog()))
    assert packed.shape == (2, 0) and joint.shape == (0,)
    assert contributions(packed) == [dict.fromkeys(contributions(np.zeros((1, 1), dtype=np.uint8))[0], 0)] * 2


@pytest.mark.parametrize(
    "change",
    [
        "future_policy",
        "future_clause",
        "inconsistent_round",
        "wrong_frame_train",
        "wrong_history",
        "nonzero_clause",
        "unknown_clause",
        "wrong_ids",
        "candidate_count",
        "candidate_rows",
        "missing_values",
        "wrong_frame",
    ],
)
def test_policy_application_rejects_inconsistent_and_future_evidence(change):
    policy, sample = select_zero_loss(catalog()), frame()
    if change == "future_policy":
        sample.update(round=5, round_num=5, train_until=4)
    elif change == "future_clause":
        policy["clauses"][0]["train_until"] = 6
    elif change == "inconsistent_round":
        sample["round_num"] = 7
    elif change == "wrong_frame_train":
        sample["train_until"] = 4
    elif change == "wrong_history":
        sample["history_sha256"] = "b" * 64
    elif change == "nonzero_clause":
        policy["clauses"][0].update(historical_count=1, percent=20)
    elif change == "unknown_clause":
        policy["clauses"][0].update(opportunities=0, percent=None, evidence="unknown_opportunity")
    elif change == "wrong_ids":
        policy["condition_ids"].reverse()
    elif change == "candidate_count":
        sample["candidate_count"] = 18
    elif change == "candidate_rows":
        sample["candidates"] = np.zeros((18, 6), dtype=np.uint8)
    elif change == "missing_values":
        sample["values"] = {}
    else:
        sample = None
    with pytest.raises(ValueError):
        policy_masks(sample, policy)


def test_frozen_policy_can_predict_a_later_draw_without_relearning_its_evidence():
    sample = frame()
    sample.update(round=7, round_num=7, train_until=6, history_sha256="b" * 64)
    _, joint = policy_masks(sample, select_zero_loss(catalog()))
    assert joint.any()


def test_nonzero_padding_is_rejected_at_candidate_boundary(monkeypatch):
    monkeypatch.setattr(catalog_api, "masks", lambda *_args: np.asarray([[0, 128], [0, 0]], dtype=np.uint8))
    with pytest.raises(ValueError, match="padding"):
        policy_masks(frame(9), select_zero_loss(catalog()))


def test_contributions_distinguish_standalone_sequential_and_exclusive_overlap():
    rows = np.asarray([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=np.uint8)
    assert contributions(np.packbits(rows, axis=1, bitorder="little")) == [
        {"standalone_removed": 2, "sequential_added_removed": 2, "exclusive_removed": 1},
        {"standalone_removed": 2, "sequential_added_removed": 1, "exclusive_removed": 0},
        {"standalone_removed": 2, "sequential_added_removed": 1, "exclusive_removed": 1},
    ]


def test_random_contributions_match_leave_one_out_scalar_oracle_and_order_invariance():
    rng = np.random.default_rng(930)
    for _ in range(40):
        count, width = int(rng.integers(0, 10)), int(rng.integers(0, 32))
        rows = rng.integers(0, 2, size=(count, width), dtype=np.uint8).astype(bool)
        result = contributions(np.packbits(rows, axis=1, bitorder="little"))
        union = rows.any(axis=0)
        assert sum(row["sequential_added_removed"] for row in result) == int(union.sum())
        for index, item in enumerate(result):
            others = np.delete(rows, index, axis=0).any(axis=0)
            assert item["standalone_removed"] == int(rows[index].sum())
            assert item["exclusive_removed"] == int((union & ~others).sum())
            assert item["sequential_added_removed"] == int((rows[index] & ~rows[:index].any(axis=0)).sum())
        reverse = contributions(np.packbits(rows[::-1], axis=1, bitorder="little"))[::-1]
        assert [row["exclusive_removed"] for row in reverse] == [row["exclusive_removed"] for row in result]


@pytest.mark.parametrize(
    "packed",
    [
        np.zeros((2, 2), dtype=float),
        np.zeros((2, 2), dtype=np.int8),
        np.zeros(2, dtype=np.uint8),
        np.zeros((2, 2, 2), dtype=np.uint8),
    ],
)
def test_invalid_packed_shapes_and_dtypes_are_rejected(packed):
    with pytest.raises(ValueError):
        contributions(packed)


def test_not_in_boundary_and_repeat_validation():
    source = catalog([clause("unseen", op="not_in", value=[1, 2, 3, 4, 5])])
    _, joint = policy_masks(frame(), select_zero_loss(source))
    assert np.unpackbits(joint, bitorder="little")[:17].sum() == 3
    source["conditions"][0]["value"] = 1
    with pytest.raises(ValueError):
        select_zero_loss(source)
    source = catalog([clause("repeat", context={"kind": "exact_run", "value": 0, "length": 0})])
    with pytest.raises(ValueError):
        select_zero_loss(source)
