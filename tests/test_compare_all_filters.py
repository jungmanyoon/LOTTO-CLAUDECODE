"""Orchestration contracts: full-family OR, fixed chronology and objective separation."""

import numpy as np
import pytest

from src.scripts import compare_all_filters as runner


def fixture_frame(number=101, count=1300):
    candidates = np.tile(np.array([1, 2, 3, 4, 5, 6], dtype=np.uint8), (count, 1))
    return {
        "round": number,
        "train_until": number - 1,
        "candidates": candidates,
        "values": {"feature": np.arange(count)},
        "availability": {"feature": True},
        "current_runs": {},
        "base_allowed": np.zeros(count, dtype=bool),
        "orders": {mode: np.arange(count, dtype=np.int32) for mode in runner.MODES},
    }


def fake_masks(frame, catalog):
    conditions = catalog["conditions"] if isinstance(catalog, dict) else catalog
    masks = [frame["values"]["feature"] < clause["value"] for clause in conditions]
    return np.packbits(np.asarray(masks, dtype=bool), axis=1, bitorder="little")


def test_policy_union_and_empty_policy_ignore_old_base(monkeypatch):
    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    catalog = {"conditions": [{"id": "a", "value": 3}, {"id": "b", "value": 5}]}
    frame = fixture_frame(count=67)
    policies = [{"clauses": []}, {"clauses": [0]}, {"clauses": [0, 1]}]
    allowed = runner.policy_allowed(frame, catalog, policies)
    assert allowed.sum(axis=1).tolist() == [67, 64, 62]
    assert runner.policy_allowed(frame, catalog, [{"clauses": []}]).all()
    assert runner.policy_id([0, 1], catalog) == runner.policy_id([1, 0], catalog)


def test_subset_preserves_random_index_alignment():
    frame = fixture_frame(count=67)
    indices = np.array([66, 2, 15])
    small = runner.subset_frame(frame, indices)
    assert small["values"]["feature"].tolist() == [66, 2, 15]
    assert np.array_equal(small["candidates"], frame["candidates"][indices])


def test_probe_uses_uniform_order_and_every_condition(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "PROBE", 64)
    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    catalog = {"conditions": [{"id": "a", "value": 3}, {"id": "b", "value": 5}]}

    class Provider:
        def frame(self, number):
            frame = fixture_frame(number, 128)
            frame["orders"]["uniform"] = np.arange(127, -1, -1)
            return frame

        def winner(self, number):
            frame = fixture_frame(number, 1)
            frame["values"]["feature"][:] = 4 if number % 2 else 0
            return frame

    masks, winners = runner.build_probe(Provider(), list(range(1, 11)), catalog, tmp_path)
    assert masks.shape == (2, 10)
    assert not masks.any()  # Probe is 127..64, not lexicographic 0..63.
    assert int(winners[0]).bit_count() == 5
    assert int(winners[1]).bit_count() == 10
    assert (tmp_path / "training_probe.npz").is_file()


def test_full_scoring_records_non_probe_survivors(monkeypatch):
    monkeypatch.setattr(runner, "PROBE", 64)
    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    catalog = {"conditions": [{"id": "a", "value": 1200}]}

    class Provider:
        def frame(self, number):
            return fixture_frame(number)

        def label(self, frame):
            frame["hits"] = (np.arange(1300) % 7).astype(np.uint8)

        def winner(self, number):
            return fixture_frame(number, 1)

    result = runner.score_frames(Provider(), [101, 102], catalog, [{"clauses": []}, {"clauses": [0]}])
    totals = np.asarray(result["totals"])
    assert totals[0, 0, [0, 3, 4, 5]].tolist() == [2000, 2600, 0, 2]
    assert totals[1, 0, [0, 3, 4, 5]].tolist() == [200, 200, 2, 0]
    assert result["per_draw"][0]["non_probe_survivors"] == [1236, 100]


def objective_fixture():
    policies = [
        {"id": "none", "clauses": []},
        {"id": "compressed", "clauses": [0]},
        {"id": "prize", "clauses": [1]},
        {"id": "insufficient", "clauses": [2]},
    ]
    tune = np.zeros((4, len(runner.MODES), 6), dtype=np.int64)
    selection = tune.copy()
    tune[:, :, 0], selection[:, :, 0] = 60000, 30000
    tune[:, :, 3], selection[:, :, 3] = 1800000, 900000
    tune[:, :, 5], selection[:, :, 5] = 60, 30
    tune[:, :, 1:3], selection[:, :, 1:3] = [1000, 50], [500, 25]
    tune[1, :, 3], selection[1, :, 3] = 900000, 450000
    tune[1, :, 5], selection[1, :, 5] = 54, 27
    tune[2, :, 3], selection[2, :, 3] = 1500000, 750000
    tune[2, :, 5], selection[2, :, 5] = 57, 29
    selection[2, 2, 1], selection[2, 3, 2] = 800, 100
    tune[3, :, 3], selection[3, :, 3] = 60000, 30000
    tune[3, :, 4] = 1
    selection[3, :, 1:3] = [9999, 999]
    return policies, {"totals": tune.tolist()}, {"totals": selection.tolist()}


def test_all_integer_loss_capacities_and_distinct_objectives():
    policies, training, selection = objective_fixture()
    result = runner.choose_policies(policies, training, selection)
    assert list(result["risk_curve"]) == [str(value) for value in range(61)]
    assert result["risk_curve"]["0"]["filter_index"] == 0
    assert result["risk_curve"]["3"]["filter_index"] == 2
    assert result["risk_curve"]["6"]["filter_index"] == 1
    assert result["primary"]["compression_balance"]["filter_index"] == 1
    assert result["primary"]["prize_any"] == {"filter_index": 2, "mode": "ml"}
    assert result["primary"]["prize_four"] == {"filter_index": 2, "mode": "blend"}
    assert result["filter_metrics"][3]["complete_sample_budget"] is False


def test_selection_refuses_missing_complete_budget_or_no_filter_reference():
    policies, training, selection = objective_fixture()
    training["totals"] = np.asarray(training["totals"])
    training["totals"][:, :, 4] = 1
    with pytest.raises(RuntimeError, match="complete"):
        runner.choose_policies(policies, training, selection)
    policies, training, selection = objective_fixture()
    training["totals"][0] = training["totals"][1]
    with pytest.raises(RuntimeError, match="Unfiltered"):
        runner.choose_policies(policies, training, selection)


def test_frame_adapter_separates_prior_features_and_target_labels(monkeypatch, tmp_path):
    runner.write(tmp_path / "generation.json", {"frames": []})
    records = [{"round": number, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7} for number in range(1, 5)]
    monkeypatch.setattr(runner.source, "load_frame", lambda *args: fixture_frame(args[1]))

    def augment(frame, prior):
        assert [row[0] for row in prior] == list(range(1, frame["round"]))
        assert frame["train_until"] == frame["round"] - 1
        return frame

    monkeypatch.setattr(runner.catalog_api, "augment_frame", augment)
    monkeypatch.setattr(
        runner.legacy_features,
        "prepare_conditions",
        lambda *args, **kwargs: {
            "values": {"feature": np.array([0])},
            "availability": {"feature": True},
            "current_runs": {},
        },
    )
    frames = runner.Frames(tmp_path, records)
    frame = frames.frame(3)
    assert "hits" not in frame
    assert frames.label(frame)["round"] == 3
    assert (frame["hits"] == 6).all()
    assert not frame["bonus_hits"].any()
    assert len(frames.winner(3)["candidates"]) == 1


def test_train_stream_and_model_fit_serialize_only_tune(monkeypatch, tmp_path):
    class Provider:
        def frame(self, number):
            return fixture_frame(number, 10)

        def label(self, frame):
            frame["hits"] = np.zeros(10, dtype=np.uint8)

    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    catalog = {"conditions": [{"id": "a", "value": 3}]}
    policies = [{"id": "p", "clauses": [0]}]
    selected = {"primary": {"prize_any": {"filter_index": 0}}}
    seen = []

    def fit(stream, **kwargs):
        rows = list(stream)
        seen.append(([row["round"] for row in rows], kwargs))
        assert all("allowed" in row and "hits" in row for row in rows)
        return (None if kwargs["metric"] == "four_plus" else {"model": True}), {"status": "ready"}

    monkeypatch.setattr(runner, "fit_conditional_ranker", fit)
    models, indices = runner.fit_models(Provider(), [1, 2], catalog, policies, selected, tmp_path)
    assert len(models) == 2 and indices == [0] and len(seen) == 4
    assert runner.read(tmp_path / "conditional_training.json")["unfiltered_any_prize"]["artifact_sha256"]


def test_model_controls_are_selected_only_from_selection_draws(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "BUDGET", 3)
    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    catalog = {"conditions": [{"id": "a", "value": 2}]}
    policies = [{"id": "p", "clauses": [0]}]
    models = {"unfiltered_any_prize": "good", "filter_0_four_plus": "bad"}

    class Provider:
        def frame(self, number):
            return fixture_frame(number, 10)

        def label(self, frame):
            assert frame["round"] in (101, 102)
            frame["hits"] = np.array([0] * 7 + [4, 4, 4], dtype=np.uint8)

    def rank(model, frame):
        assert frame["allowed"].all()
        return (np.arange(9, -1, -1) if model == "good" else np.arange(10)), {"status": "ready"}

    monkeypatch.setattr(runner, "rank_survivors", rank)
    result = runner.refine_models(Provider(), [101, 102], catalog, policies, {}, models, [0], tmp_path)
    assert result["chosen"]["improved_any"]["mode"] == "unfiltered_any_prize"
    assert result["scores"]["0:unfiltered_any_prize"] == [6, 6, 2]
    assert len(result["ranks"]) == 2
    assert (tmp_path / "selection_ranks" / "101.npz").is_file()


def test_unavailable_model_is_not_silently_replaced(monkeypatch):
    monkeypatch.setattr(
        runner, "rank_survivors", lambda *args: (np.array([], dtype=np.int32), {"status": "unavailable"})
    )
    assert runner.model_orders(fixture_frame(), {"missing": None}) == {}
