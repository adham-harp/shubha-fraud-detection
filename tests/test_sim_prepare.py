import pandas as pd
import pytest

from shubha.sim import prepare as prep
from shubha.sim.generator import COLUMNS, generate

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def data():
    return generate(20_000, 7)


@pytest.fixture(scope="module")
def parts(data):
    return prep.prepare(data)


def test_zero_overlap_and_test_cut_first(data, parts):
    train_idx = set(parts["train_sample"].index)
    test_idx = set(parts["test_natural"].index)
    assert not train_idx & test_idx
    # the test set equals the stratified split of the CLEAN data with seed 42 (cut before any train sampling)
    _, test = prep.stratified_split(prep.check_and_clean(data), 0.2, 42)
    assert list(test.index) == sorted(test_idx)


def test_test_rate_is_natural(data, parts):
    assert abs(parts["test_natural"][prep.LABEL].mean() - data[prep.LABEL].mean()) < 0.002
    assert len(parts["test_natural"]) == pytest.approx(0.2 * len(data), abs=2)


def test_train_is_every_row_outside_the_test_set(data, parts):
    train, test = parts["train_sample"], parts["test_natural"]
    assert len(train) + len(test) == len(prep.check_and_clean(data))
    assert abs(train[prep.LABEL].mean() - test[prep.LABEL].mean()) < 0.002
    assert 0.35 <= train[prep.LABEL].mean() <= 0.45


def test_validation_split_keeps_training_mix(parts):
    fit, val = prep.stratified_split(parts["train_sample"], 0.2, 42)
    share = parts["train_sample"][prep.LABEL].mean()
    assert abs(fit[prep.LABEL].mean() - share) < 0.01 and abs(val[prep.LABEL].mean() - share) < 0.01


def test_split_rejects_bad_arguments(data):
    with pytest.raises(ValueError):
        prep.stratified_split(data, 1.5, 1)
    with pytest.raises(ValueError):
        prep.stratified_split(data.drop(columns=[prep.LABEL]), 0.2, 1)
    with pytest.raises(ValueError):
        prep.stratified_split(pd.concat([data.head(10), data.head(10)]), 0.2, 1)


def test_ranges(parts):
    console, held = parts["console_range"], parts["held_out"]
    assert console["step"].between(1, 240).all() and held["step"].between(241, 720).all()
    assert len(console) + len(held) == len(parts["test_natural"])


def test_check_rejects_bad_data(data):
    with pytest.raises(ValueError):
        prep.check_and_clean(data.drop(columns=["kyc_level"]))
    bad = data.copy()
    bad.loc[0, "amount"] = -1
    with pytest.raises(ValueError):
        prep.check_and_clean(bad)
    bad = data.copy()
    bad.loc[0, "isFraud"] = 2
    with pytest.raises(ValueError):
        prep.check_and_clean(bad)
    assert list(prep.check_and_clean(data).columns) == COLUMNS


def test_drops_exact_duplicates_only(data):
    dup = pd.concat([data.head(5), data.head(1)], ignore_index=True)
    assert len(prep.check_and_clean(dup)) == 5


def test_cli_writes_and_refuses_overwrite(tmp_path, data):
    src = tmp_path / "in.csv"
    data.to_csv(src, index=False)
    out = tmp_path / "out"
    assert prep.main(["--input", str(src), "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(prep.OUTPUT_FILES)
    before = (out / "train_sample.csv").read_bytes()
    assert prep.main(["--input", str(src), "--out", str(out)]) == 2
    assert (out / "train_sample.csv").read_bytes() == before
