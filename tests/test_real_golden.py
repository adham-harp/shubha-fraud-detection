"""The pipeline output on a fixed synthetic pair must not change when the code is reorganised (memory work).

The hashes were made BEFORE the memory refactoring, with the code of commit b5d9079. Floats are rounded to nine
digits first, so the test does not depend on the last bit of a platform's arithmetic.
"""
from shubha.ai.train_real import main
from tests.golden_helper import canonical_hash
from tests.ieee_fixture import make_ieee

MODEL_HASH = "49a2baa325bd83a205e58d3d5ec1a92d62467444e84cb698c82665713f6130ad"
REPORT_HASH = "dc61ed781c867d91ed7ca8bb7a3081fc6b983f270291295ceb5dd24a096292a5"
# added or reworded after b5d9079
VOLATILE = ("transaction_sha256", "repeat", "notes", "test_scored_once", "curves", "feature_set")


def test_model_and_report_are_unchanged_by_the_memory_refactoring(tmp_path):
    t, i = make_ieee(tmp_path, n=4000, seed=0, name="g")
    assert main(["--dataset", "ieee-cis", "--transaction", str(t), "--identity", str(i), "--out",
                 str(tmp_path / "gbm_g.json"), "--version", "gbm-golden", "--runs", str(tmp_path / "r.jsonl"),
                 "--n-trees", "15", "--max-depth", "3"]) == 0
    assert canonical_hash(tmp_path / "gbm_g.json") == MODEL_HASH
    assert canonical_hash(tmp_path / "gbm_g.report.json", drop=VOLATILE) == REPORT_HASH


def test_streamed_v_rule_equals_the_in_memory_rule(tmp_path):
    from shubha.ai import real_data as rd
    t, i = make_ieee(tmp_path, n=3000, seed=4, name="v")
    frame, _, _ = rd.read_tables(t, i)
    train, _, _ = rd.time_split(frame["TransactionDT"].to_numpy(), frame["TransactionID"].to_numpy())
    kept, all_infinite = rd.stream_v_rule(t, train, len(frame), chunksize=700)
    assert kept == rd.select_v_columns(frame, train) and all_infinite == []


def test_out_name_must_match_the_ignored_shape(tmp_path):
    t, i = make_ieee(tmp_path, n=300, name="n")
    for name in ("model.json", "gbm.json", "gbm_x.txt", "gbm_x.report.json", "nb_v9.json"):
        assert main(["--dataset", "ieee-cis", "--transaction", str(t), "--identity", str(i), "--out",
                     str(tmp_path / name), "--version", "v", "--runs", str(tmp_path / "r.jsonl")]) == 2
        assert not (tmp_path / name).exists()
