"""Tests for the offline error analysis (shubha.ai.error_analysis) on a synthetic training-sample-shaped CSV."""

import re

import numpy as np
import pandas as pd
import pytest

from shubha.ai import error_analysis as ea
from shubha.ai import train
from shubha.ai.evaluate import confusion_counts
from shubha.ai.feature_sets import get_extractor
from shubha.ai.rules import RULE_NAMES, rule_hits
from shubha.sampling import stratified_split
from shubha.stats import wilson_interval

ACCOUNT_PREFIX = "CSECRETNAME"
ODD_AMOUNT = 123456.78  # a distinctive amount that must never appear in the report


def synthetic_sample(n_fraud=60, n_legit=340, seed=7):
    """A small PaySim-shaped training sample with about 15% fraud, all columns of the real file.

    Most fraud empties the sender's account; some does not (these become false negatives), and some
    legitimate rows empty the account too (these become false positives).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_fraud):
        balance = float(rng.integers(20_000, 900_000))
        empties = i % 6 != 0
        amount = balance if empties else round(balance * 0.3, 2)
        rows.append({"step": int(1 + i % 700), "type": "TRANSFER" if i % 2 else "CASH_OUT", "amount": amount,
                     "nameOrig": f"{ACCOUNT_PREFIX}O{i}", "oldbalanceOrg": balance,
                     "newbalanceOrig": balance - amount if empties else balance - amount,
                     "nameDest": f"{ACCOUNT_PREFIX}D{i}", "oldbalanceDest": 0.0 if i % 3 else 500.0,
                     "newbalanceDest": 0.0, "isFraud": 1, "isFlaggedFraud": 0})
    kinds = ("PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT")
    for i in range(n_legit):
        balance = float(rng.integers(0, 400_000))
        drained = i % 9 == 0 and balance > 0
        amount = balance if drained else round(float(rng.integers(50, 20_000)), 2)
        kind = kinds[i % 5] if not drained else "CASH_OUT"
        rows.append({"step": int(1 + (i * 7) % 700), "type": kind, "amount": amount,
                     "nameOrig": f"{ACCOUNT_PREFIX}L{i}", "oldbalanceOrg": balance,
                     "newbalanceOrig": max(0.0, balance - amount), "nameDest": f"{ACCOUNT_PREFIX}M{i}",
                     "oldbalanceDest": float(rng.integers(0, 50_000)), "newbalanceDest": 0.0, "isFraud": 0,
                     "isFlaggedFraud": 0})
    frame = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return frame


@pytest.fixture
def sample_csv(tmp_path):
    path = tmp_path / "train_sample.csv"
    synthetic_sample().to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def result():
    return ea.analyse(synthetic_sample(), "v2")


def reference_predictions(frame, strategy, threshold, feature_set="v2", seed=42):
    """Independent re-run: split, rebalance, fit, predict, with plain loops. Returns (labels, predictions, rows)."""
    fit_rows, validation = stratified_split(frame, test_fraction=0.2, seed=seed)
    balanced = train._resample(fit_rows, strategy, seed)
    extract = get_extractor(feature_set)
    from shubha.ai.naive_bayes import NaiveBayes

    model = NaiveBayes().fit([extract(r) for r in balanced.to_dict("records")],
                             balanced["isFraud"].astype(int).tolist())
    rows = validation.to_dict("records")
    probabilities = model.predict_proba([extract(r) for r in rows])
    return [int(r["isFraud"]) for r in rows], [int(p >= threshold) for p in probabilities], rows


# ---- confusion counts and slices ----

def test_confusion_matches_an_independent_reference(result):
    labels, predictions, _ = reference_predictions(synthetic_sample(), result["strategy"], result["threshold"])
    expected = confusion_counts(labels, predictions)
    got = ea._slice_counts(result["cases"])
    assert {k: got[k] for k in ("tp", "fp", "fn", "tn")} == expected
    assert got["rows"] == len(labels) == result["validation_rows"]
    assert got["fraud"] == sum(labels)


def test_the_validation_split_is_the_training_one(result):
    _, validation = stratified_split(synthetic_sample(), test_fraction=0.2, seed=42)
    assert result["validation_rows"] == len(validation)
    assert sum(c["label"] for c in result["cases"]) == int(validation["isFraud"].sum())


@pytest.mark.parametrize("key,order", [("type", ea.KNOWN_TYPES), ("amount_band", ea.AMOUNT_BANDS),
                                       ("orig_state", ea.ORIG_STATES)])
def test_slice_counts_add_up_to_the_totals(result, key, order):
    totals = ea._slice_counts(result["cases"])
    parts = [ea._slice_counts(cases) for _, cases in ea._group(result["cases"], key, order)]
    for field in ("rows", "fraud", "tp", "fp", "fn", "tn"):
        assert sum(p[field] for p in parts) == totals[field]


def test_number_of_rules_slices_add_up_and_rule_slices_match_rule_hits(result):
    totals = ea._slice_counts(result["cases"])
    overlapping, by_count = ea._rule_slices(result["cases"])
    assert sum(len(cases) for _, cases in by_count) == totals["rows"]
    assert [label for label, _ in overlapping] == [*RULE_NAMES, ea.NO_RULE]
    assert len(overlapping[-1][1]) == len(by_count[0][1])
    for name, cases in overlapping[:-1]:
        assert all(name in c["hits"] for c in cases)


def test_slice_assignment_follows_the_row_values():
    frame = synthetic_sample()
    result = ea.analyse(frame, "v2")
    _, validation = stratified_split(frame, test_fraction=0.2, seed=42)
    by_type = validation["type"].value_counts().to_dict()
    for kind, cases in ea._group(result["cases"], "type", ea.KNOWN_TYPES):
        assert len(cases) == by_type.get(kind, 0)


def test_rule_flag_matches_the_rules_module(result):
    assert all(c["rules"] == int(bool(c["hits"])) for c in result["cases"])
    row = {"step": 4, "type": "TRANSFER", "amount": 20_000.0, "oldbalanceOrg": 20_000.0, "oldbalanceDest": 0.0}
    assert set(rule_hits(row)) == set(RULE_NAMES)


def test_disagreement_groups_cover_all_rows(result):
    both = [c for c in result["cases"]]
    groups = [[c for c in both if c["model"] == m and c["rules"] == r] for m in (1, 0) for r in (1, 0)]
    assert sum(len(g) for g in groups) == len(both)
    text = "\n".join(ea._disagreement_table(both))
    assert len(text.strip().splitlines()) == 6  # header, divider, four groups
    rows = re.findall(r"^\| (yes|no) \| (yes|no) \| ([\d,]+) \|", text, flags=re.M)
    assert [int(n.replace(",", "")) for _, _, n in rows] == [len(g) for g in groups]


# ---- Wilson intervals and edge cases ----

def test_intervals_contain_the_rate_and_use_the_stats_module():
    for successes, total in [(0, 5), (5, 5), (3, 10), (1, 1), (50, 400)]:
        rate, low, high = ea._ratio(successes, total)
        assert (low, high) == wilson_interval(successes, total)
        assert 0.0 <= low <= rate <= high <= 1.0


def test_an_empty_denominator_is_not_available_and_never_raises():
    assert ea._ratio(0, 0) is None
    counts = {"rows": 0, "fraud": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    metrics = ea.metrics_for(counts)
    assert metrics == {"precision": None, "recall": None, "f1": None}
    assert ea._interval_text(None) == "n/a"
    # one side defined only: still no F1
    assert ea.metrics_for({**counts, "rows": 3, "fn": 3, "fraud": 3})["f1"] is None
    assert ea.metrics_for({**counts, "rows": 3, "fp": 3})["recall"] is None


def test_zero_true_positives_gives_zero_f1_not_na():
    metrics = ea.metrics_for({"rows": 4, "fraud": 2, "tp": 0, "fp": 1, "fn": 2, "tn": 1})
    assert metrics["f1"] == 0.0 and metrics["precision"][0] == 0.0 and metrics["recall"][0] == 0.0


def test_empty_slices_are_listed_with_na_and_the_known_ones_always_appear(result):
    text = ea.build_report(result)
    assert "| DEBIT |" in text and "| very_high |" in text and "| no_balance |" in text
    # a slice with no rows prints n/a for both rates
    empty = "\n".join(ea._slice_table("T", [("nothing", [])], ea._slice_counts(result["cases"])))
    assert re.search(r"\| nothing \| 0 \| 0 \| 0 \| 0 \| 0 \| 0 \| n/a \| n/a \| n/a \| 0\.00% \| 0\.00% \|", empty)


def test_a_slice_without_any_fraud_or_only_fraud():
    legit = [{"label": 0, "model": 0}, {"label": 0, "model": 1}]
    fraud = [{"label": 1, "model": 1}, {"label": 1, "model": 1}]
    only_legit = ea.metrics_for(ea._slice_counts(legit))
    assert only_legit["recall"] is None and only_legit["precision"][0] == 0.0 and only_legit["f1"] is None
    only_fraud = ea.metrics_for(ea._slice_counts(fraud))
    assert only_fraud["precision"][0] == 1.0 and only_fraud["recall"][0] == 1.0 and only_fraud["f1"] == 1.0


def test_share_with_no_errors_is_na():
    totals = {"fp": 0, "fn": 0}
    table = "\n".join(ea._slice_table("T", [("x", [{"label": 0, "model": 0}])], totals))
    assert table.rstrip().endswith("| n/a | n/a |")


def test_a_report_without_false_positives_says_so(result):
    perfect = [{**c, "model": c["label"]} for c in result["cases"]]
    text = "\n".join(ea._reason_table(result["model"], perfect))
    assert "No false positives" in text


def test_reason_counts_are_aggregates_and_sorted(result):
    text = "\n".join(ea._reason_table(result["model"], result["cases"]))
    false_positives = sum(1 for c in result["cases"] if c["label"] == 0 and c["model"] == 1)
    assert f"False positives analysed: {false_positives:,}." in text
    counts = [int(m.replace(",", "")) for m in re.findall(r"\| ([\d,]+) \| [\d.]+% \|$", text, flags=re.M)]
    assert counts == sorted(counts, reverse=True)
    assert len(counts) <= ea.TOP_REASONS
    assert all(count <= false_positives for count in counts)


# ---- the full run ----

def test_run_writes_a_markdown_report_with_the_honesty_paragraph(sample_csv, tmp_path):
    out = tmp_path / "tables.md"
    text = ea.run(sample_csv, out, "v2")
    assert out.read_text(encoding="utf-8") == text
    assert text.startswith("# Error analysis")
    for heading in ("## Setup", "## Confusion matrix", "### By transaction type", "### By amount band",
                    "### By sender-account state", "### By rule", "## Model and rules disagree",
                    "## Reasons shown on false positives", "## Honest limits"):
        assert heading in text
    tail = text.split("## Honest limits")[1]
    for phrase in ("6.2% fraud", "synthetic", "demographic", "fairness", "inflated"):
        assert phrase in tail
    assert text.rstrip().endswith(ea.HONESTY)
    assert not list(tmp_path.glob("*.part"))


def test_the_output_is_identical_on_two_runs(sample_csv, tmp_path):
    first = ea.run(sample_csv, tmp_path / "a.md", "v2")
    second = ea.run(sample_csv, tmp_path / "b.md", "v2")
    assert first == second


def test_both_feature_sets_run(sample_csv, tmp_path):
    assert "| Feature set | v1 |" in ea.run(sample_csv, tmp_path / "v1.md", "v1")
    assert "| Feature set | v2 |" in ea.run(sample_csv, tmp_path / "v2.md", "v2")


def test_the_report_holds_no_row_level_values(sample_csv, tmp_path):
    frame = synthetic_sample()
    frame.loc[0, "amount"] = ODD_AMOUNT
    frame.to_csv(sample_csv, index=False)
    text = ea.run(sample_csv, tmp_path / "t.md", "v2")
    assert ACCOUNT_PREFIX not in text
    assert "123456" not in text and "123,456" not in text
    for amount in frame["amount"].head(40):
        assert f"{amount:.2f}" not in text
    assert "nameOrig" not in text and "nameDest" not in text


def test_the_setup_table_matches_the_run(sample_csv, tmp_path):
    text = ea.run(sample_csv, tmp_path / "t.md", "v2")
    _, validation = stratified_split(synthetic_sample(), test_fraction=0.2, seed=42)
    assert f"| Validation rows analysed | {len(validation):,} |" in text
    assert "| Seed | 42 |" in text


def test_the_threshold_comes_from_the_training_validation_split(sample_csv, tmp_path):
    frame = synthetic_sample()
    _, chosen = train.compare_strategies(frame, runs_path=None, feature_set="v2")
    text = ea.run(sample_csv, tmp_path / "t.md", "v2")
    assert f"| Threshold (chosen on this validation split) | {chosen['threshold']:.1f} |" in text
    assert f"| Balancing strategy (chosen on this validation split) | {chosen['strategy']} |" in text


def test_no_experiment_log_is_written(sample_csv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ea.run(sample_csv, tmp_path / "t.md", "v2")
    assert not (tmp_path / "experiments").exists()


# ---- guard ----

@pytest.mark.parametrize("name", ["test_natural.csv", "TEST_NATURAL.csv", "console_range.csv", "Console_Range.CSV",
                                  "clean.csv", "Clean.csv", "my_clean_copy.csv", "data_test_natural_v2.csv"])
def test_a_forbidden_file_name_is_refused(tmp_path, name):
    path = tmp_path / name
    synthetic_sample().to_csv(path, index=False)
    with pytest.raises(ea.RefusedError, match="training sample only"):
        ea.run(path, tmp_path / "out.md", "v2")
    assert not (tmp_path / "out.md").exists()


def test_a_forbidden_name_is_refused_through_a_symlink(tmp_path):
    real = tmp_path / "clean.csv"
    synthetic_sample().to_csv(real, index=False)
    link = tmp_path / "train_sample.csv"
    try:
        link.symlink_to(real)
    except OSError:
        pytest.skip("symbolic links are not available")
    with pytest.raises(ea.RefusedError):
        ea.run(link, tmp_path / "out.md", "v2")


def test_a_file_that_looks_like_the_natural_rate_test_set_is_refused(tmp_path):
    frame = synthetic_sample(n_fraud=1, n_legit=800)
    frame["step"] = [300 + i % 400 for i in range(len(frame))]
    path = tmp_path / "some_sample.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ea.RefusedError, match="fraud share under 1%"):
        ea.run(path, tmp_path / "out.md", "v2")
    assert not (tmp_path / "out.md").exists()


@pytest.mark.parametrize("steps", ["console", "any"])
def test_a_file_with_a_natural_fraud_share_is_refused_whatever_its_steps_and_name(tmp_path, steps):
    """A renamed console_range.csv (steps 1-250, about 0.13% fraud) must be refused as well."""
    frame = synthetic_sample(n_fraud=1, n_legit=800)
    frame["step"] = [1 + i % 250 for i in range(len(frame))] if steps == "console" else [1 + i % 743
        for i in range(len(frame))]
    path = tmp_path / "x.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ea.RefusedError, match="under 1%"):
        ea.run(path, tmp_path / "out.md", "v2")
    assert not (tmp_path / "out.md").exists()


def test_high_steps_alone_are_fine_in_a_training_sample(sample_csv, tmp_path):
    assert synthetic_sample()["step"].max() > ea.CONSOLE_LAST_STEP
    assert ea.run(sample_csv, tmp_path / "ok.md", "v2")


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ea.RefusedError, match="does not exist"):
        ea.run(tmp_path / "nope.csv", tmp_path / "out.md", "v2")


def test_an_existing_output_is_never_overwritten(sample_csv, tmp_path):
    out = tmp_path / "tables.md"
    out.write_text("keep me", encoding="utf-8")
    with pytest.raises(ea.RefusedError, match="already exists"):
        ea.run(sample_csv, out, "v2")
    assert out.read_text(encoding="utf-8") == "keep me"


def test_a_leftover_part_file_or_missing_folder_is_refused(sample_csv, tmp_path):
    (tmp_path / "t.md.part").write_text("old", encoding="utf-8")
    with pytest.raises(ea.RefusedError, match="part"):
        ea.run(sample_csv, tmp_path / "t.md", "v2")
    with pytest.raises(ea.RefusedError, match="does not exist"):
        ea.run(sample_csv, tmp_path / "missing_folder" / "t.md", "v2")
    assert not (tmp_path / "missing_folder").exists()


def test_out_equal_to_train_is_refused(sample_csv):
    with pytest.raises(ea.RefusedError):
        ea.run(sample_csv, sample_csv, "v2")


def test_a_json_model_file_is_never_read(sample_csv, tmp_path, monkeypatch):
    """The analysis fits its own model; loading a saved model would be a bug."""
    from shubha.ai.naive_bayes import NaiveBayes

    def boom(*args, **kwargs):
        raise AssertionError("a saved model must not be loaded")

    monkeypatch.setattr(NaiveBayes, "load", boom)
    assert ea.run(sample_csv, tmp_path / "t.md", "v2")


def test_a_bad_csv_is_a_processing_error_not_a_crash(tmp_path):
    frame = synthetic_sample().drop(columns=["isFraud"])
    path = tmp_path / "train_sample.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ea.ProcessingError, match="isFraud"):
        ea.run(path, tmp_path / "out.md", "v2")
    empty = tmp_path / "empty_sample.csv"
    synthetic_sample().head(0).to_csv(empty, index=False)
    with pytest.raises(ea.ProcessingError, match="no rows"):
        ea.run(empty, tmp_path / "out2.md", "v2")
    assert not list(tmp_path.glob("out*.md*"))


def test_an_unknown_feature_set_is_refused(sample_csv, tmp_path):
    with pytest.raises(ea.RefusedError, match="feature set"):
        ea.run(sample_csv, tmp_path / "t.md", "v9")


# ---- command line ----

def test_main_exit_codes(sample_csv, tmp_path, capsys):
    out = tmp_path / "cli.md"
    assert ea.main(["--train", str(sample_csv), "--out", str(out), "--features", "v2"]) == 0
    assert out.exists() and "Wrote" in capsys.readouterr().out
    assert ea.main(["--train", str(sample_csv), "--out", str(out)]) == 2  # exists
    assert "Refused" in capsys.readouterr().err
    forbidden = tmp_path / "test_natural.csv"
    synthetic_sample().to_csv(forbidden, index=False)
    assert ea.main(["--train", str(forbidden), "--out", str(tmp_path / "x.md")]) == 2
    broken = tmp_path / "broken_sample.csv"
    broken.write_text("a,b\n1,2\n", encoding="utf-8")
    assert ea.main(["--train", str(broken), "--out", str(tmp_path / "y.md")]) == 1
    assert "No output file was created" in capsys.readouterr().err
    assert not (tmp_path / "y.md").exists()


def test_main_without_arguments_exits_with_2():
    with pytest.raises(SystemExit) as exc:
        ea.main([])
    assert exc.value.code == 2
