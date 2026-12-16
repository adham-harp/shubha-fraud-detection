"""A hostile saved-model file: targeted and random mutations of a valid GBM file must give the fixed refusal."""
import copy
import json
import random

import numpy as np
import pytest

from shubha.ai.gbm import BAD_MODEL, MAX_NODES, GradientBoosting
from shubha.ai.registry import UNKNOWN, load_model


@pytest.fixture(scope="module")
def good():
    r = np.random.default_rng(0)
    X = r.normal(size=(400, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    m = GradientBoosting(n_trees=4, max_depth=3, min_samples_leaf=5, model_version="hostile").fit(X, y)
    m.threshold = 0.5
    return m.to_dict(), X


def write(tmp_path, obj, name="m.json", raw=None):
    p = tmp_path / name
    if raw is not None:
        p.write_bytes(raw)
    else:
        p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def refused(path):
    with pytest.raises(ValueError) as err:
        GradientBoosting.load(path)
    assert str(err.value) == BAD_MODEL
    assert "hostile" not in str(err.value)


def test_valid_file_loads_and_scores(good, tmp_path):
    d, X = good
    m = GradientBoosting.load(write(tmp_path, d))
    assert np.isfinite(m.predict_raw(X)).all()


def mutate(d, fn):
    d = copy.deepcopy(d)
    fn(d)
    return d


MUTATIONS = {
    "model_type_missing": lambda d: d.pop("model_type"),
    "model_type_other": lambda d: d.__setitem__("model_type", "naive_bayes"),
    "version_int": lambda d: d.__setitem__("model_version", 5),
    "version_empty": lambda d: d.__setitem__("model_version", ""),
    "version_long": lambda d: d.__setitem__("model_version", "x" * 101),
    "feature_set_none": lambda d: d.__setitem__("feature_set", None),
    "n_features_bool": lambda d: d.__setitem__("n_features", True),
    "n_features_float": lambda d: d.__setitem__("n_features", 4.0),
    "n_features_zero": lambda d: d.__setitem__("n_features", 0),
    "n_features_huge": lambda d: d.__setitem__("n_features", 10**9),
    "n_features_mismatch": lambda d: d.__setitem__("n_features", 3),
    "names_not_list": lambda d: d.__setitem__("feature_names", "abcd"),
    "names_int_entry": lambda d: d["feature_names"].__setitem__(0, 1),
    "names_empty_entry": lambda d: d["feature_names"].__setitem__(0, ""),
    "names_long_entry": lambda d: d["feature_names"].__setitem__(0, "n" * 1000),
    "classes_swapped": lambda d: d.__setitem__("classes", [1, 0]),
    "classes_bool": lambda d: d.__setitem__("classes", [False, True]) or None,
    "classes_three": lambda d: d.__setitem__("classes", [0, 1, 2]),
    "counts_missing_key": lambda d: d["class_counts"].pop("1"),
    "counts_extra_key": lambda d: d["class_counts"].__setitem__("2", 1),
    "counts_negative": lambda d: d["class_counts"].__setitem__("0", -1),
    "counts_float": lambda d: d["class_counts"].__setitem__("0", 1.5),
    "counts_bool": lambda d: d["class_counts"].__setitem__("0", True),
    "counts_list": lambda d: d.__setitem__("class_counts", [1, 2]),
    "base_string": lambda d: d.__setitem__("base_score", "0.1"),
    "base_none": lambda d: d.__setitem__("base_score", None),
    "base_bool": lambda d: d.__setitem__("base_score", True),
    "threshold_high": lambda d: d.__setitem__("threshold", 1.5),
    "threshold_neg": lambda d: d.__setitem__("threshold", -0.1),
    "threshold_str": lambda d: d.__setitem__("threshold", "0.5"),
    "threshold_bool": lambda d: d.__setitem__("threshold", True),
    "params_list": lambda d: d.__setitem__("params", []),
    "params_extra_key": lambda d: d["params"].__setitem__("evil", 1),
    "params_string": lambda d: d["params"].__setitem__("seed", "1"),
    "trees_empty": lambda d: d.__setitem__("trees", []),
    "trees_dict": lambda d: d.__setitem__("trees", {}),
    "trees_too_many": lambda d: d.__setitem__("trees", d["trees"][:1] * 3001),
    "tree_not_dict": lambda d: d["trees"].__setitem__(0, [1, 2]),
    "tree_extra_key": lambda d: d["trees"][0].__setitem__("extra", []),
    "tree_missing_key": lambda d: d["trees"][0].pop("value"),
    "tree_empty_arrays": lambda d: [d["trees"][0].__setitem__(k, []) for k in list(d["trees"][0])],
    "tree_length_mismatch": lambda d: d["trees"][0]["value"].append(0.0),
    "tree_too_many_nodes": lambda d: [d["trees"][0].__setitem__(k, d["trees"][0][k] * 20) for k in list(d["trees"][0])],
    "feature_neg": lambda d: d["trees"][0]["feature"].__setitem__(0, -5),
    "feature_huge": lambda d: d["trees"][0]["feature"].__setitem__(0, 10**12),
    "feature_equal_n": lambda d: d["trees"][0]["feature"].__setitem__(0, 4),
    "feature_float": lambda d: d["trees"][0]["feature"].__setitem__(0, 1.0),
    "feature_bool": lambda d: d["trees"][0]["feature"].__setitem__(0, True),
    "left_self": lambda d: d["trees"][0]["left"].__setitem__(0, 0),
    "left_cycle_back": lambda d: d["trees"][0]["left"].__setitem__(1, 0),
    "left_neg": lambda d: d["trees"][0]["left"].__setitem__(0, -2),
    "left_huge": lambda d: d["trees"][0]["left"].__setitem__(0, 10**15),
    "left_out_of_range": lambda d: d["trees"][0]["left"].__setitem__(0, len(d["trees"][0]["left"])),
    "left_equals_right": lambda d: d["trees"][0]["left"].__setitem__(0, d["trees"][0]["right"][0]),
    "shared_child": lambda d: d["trees"][0]["left"].__setitem__(1, d["trees"][0]["left"][0]),
    "leaf_with_child": lambda d: d["trees"][0]["left"].__setitem__(len(d["trees"][0]["left"]) - 1, 1),
    "orphan_node": lambda d: d["trees"][0]["feature"].__setitem__(0, -1),
    "nan_left_two": lambda d: d["trees"][0]["nan_left"].__setitem__(0, 2),
    "nan_left_text": lambda d: d["trees"][0]["nan_left"].__setitem__(0, "1"),
    "threshold_string": lambda d: d["trees"][0]["threshold"].__setitem__(0, "0"),
    "threshold_null": lambda d: d["trees"][0]["threshold"].__setitem__(0, None),
    "value_null": lambda d: d["trees"][0]["value"].__setitem__(0, None),
    "value_bool": lambda d: d["trees"][0]["value"].__setitem__(0, True),
    "value_list": lambda d: d["trees"][0]["value"].__setitem__(0, [1]),
    "value_bigint": lambda d: d["trees"][0]["value"].__setitem__(0, 10**400),
    "base_bigint": lambda d: d.__setitem__("base_score", 10**400),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_targeted_mutation_is_refused_or_safe(good, tmp_path, name):
    d, X = good
    bad = mutate(d, MUTATIONS[name])
    path = write(tmp_path, bad)
    try:
        m = GradientBoosting.load(path)
    except ValueError as exc:
        assert str(exc) == BAD_MODEL
        return
    except Exception as exc:                                                    # noqa: BLE001
        pytest.fail(f"{name}: raised {type(exc).__name__} instead of the fixed ValueError")
    # a mutation that still loads (a harmless one) must still score without crashing, finite
    out = m.predict_raw(X[:5])
    assert np.isfinite(out).all()


# mutations that must be refused for sure
@pytest.mark.parametrize("name", [
    "model_type_missing", "model_type_other", "version_int", "version_empty", "version_long", "n_features_bool",
    "n_features_float", "n_features_zero", "n_features_huge", "n_features_mismatch", "names_not_list",
    "names_int_entry", "classes_swapped", "counts_missing_key", "counts_negative", "counts_float", "counts_bool",
    "base_string", "base_none", "base_bool", "threshold_high", "threshold_neg", "threshold_str", "threshold_bool",
    "params_extra_key", "params_string", "trees_empty", "trees_dict", "trees_too_many", "tree_not_dict",
    "tree_extra_key", "tree_missing_key", "tree_length_mismatch", "tree_too_many_nodes", "feature_neg",
    "feature_huge", "feature_equal_n", "feature_float", "feature_bool", "left_self", "left_cycle_back", "left_neg",
    "left_huge", "left_out_of_range", "left_equals_right", "shared_child", "leaf_with_child", "orphan_node",
    "nan_left_two", "nan_left_text", "threshold_string",
    "threshold_null", "value_null", "value_bool", "value_list", "value_bigint",
    "base_bigint", "tree_empty_arrays"])
def test_these_mutations_are_always_refused(good, tmp_path, name):
    d, _ = good
    refused(write(tmp_path, mutate(d, MUTATIONS[name])))


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_tokens_anywhere_are_refused(good, tmp_path, token):
    d, _ = good
    text = json.dumps(d)
    for marker in ('"base_score": ', '"threshold": 0.5', '"value": ['):
        idx = text.index(marker)
        if marker.endswith("0.5"):
            bad = text[:idx] + '"threshold": ' + token + text[idx + len(marker):]
        elif marker.endswith("["):
            bad = text[:idx] + marker + token + ", " + text[idx + len(marker):]
        else:
            end = text.index(",", idx)
            bad = text[:idx] + marker + token + text[end:]
        refused(write(tmp_path, None, raw=bad.encode()))


@pytest.mark.parametrize("raw", [
    b"", b"{", b"null", b"[]", b"[[[[", b'"gbm"', b"\xff\xfe\x00", b'{"model_type": "gbm"}', b"{}",
    b'{"model_type": "gbm", "trees": []}', b"\x00" * 100, b"[" * 100000, b'{"a":' * 50000,
])
def test_garbage_bytes_are_refused(tmp_path, raw):
    refused(write(tmp_path, None, raw=raw))


def test_truncated_file_at_many_points(good, tmp_path):
    d, _ = good
    text = json.dumps(d).encode()
    for cut in list(range(1, 60)) + list(range(60, len(text), max(1, len(text) // 40))):
        refused(write(tmp_path, None, raw=text[:cut], name=f"t{cut}.json"))


def test_oversize_file_is_refused_without_reading_it_all(tmp_path, monkeypatch):
    import shubha.ai.gbm as g
    monkeypatch.setattr(g, "MAX_BYTES", 100)
    refused(write(tmp_path, None, raw=b" " * 101))


def test_deeply_nested_but_small_json(tmp_path):
    refused(write(tmp_path, None, raw=(b"[" * 200000 + b"]" * 200000)))


def test_node_cap_matches_depth_cap():
    assert MAX_NODES == 127


def test_duplicate_keys_last_wins_and_is_still_validated(good, tmp_path):
    d, _ = good
    text = json.dumps(d)
    text = text.replace('"n_features": 4', '"n_features": 4, "n_features": 99999', 1)
    refused(write(tmp_path, None, raw=text.encode()))


def test_unicode_and_injection_strings_in_names_are_kept_verbatim_but_bounded(good, tmp_path):
    d, X = good
    d = copy.deepcopy(d)
    d["model_version"] = "v'; DROP TABLE x;--<script>"
    d["feature_names"][0] = "é\U0001f600"
    m = GradientBoosting.load(write(tmp_path, d))
    assert m.model_version.startswith("v'") and m.feature_names[0] == "é\U0001f600"
    d["feature_names"][0] = "‮é"                 # a bidi control character is not printable: refused
    with pytest.raises(ValueError):
        GradientBoosting.load(write(tmp_path, d))


def test_100_random_mutations_never_escape_as_other_exceptions(good, tmp_path):
    d, X = good
    rnd = random.Random(1234)
    junk = [None, True, False, -1, 0, 1, 2, 10**9, 10**30, 1.5, -2.5, 1e308, "", "x", "0", [], {}, [1], {"a": 1}]

    def walk(obj, path=()):
        yield path
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from walk(v, path + (k,))
        elif isinstance(obj, list):
            for i in range(len(obj)):
                yield from walk(obj[i], path + (i,))

    for i in range(100):
        bad = copy.deepcopy(d)
        for _ in range(rnd.choice([1, 1, 2, 3])):
            paths = [p for p in walk(bad) if p]
            p = rnd.choice(paths)
            parent = bad
            for k in p[:-1]:
                parent = parent[k]
            action = rnd.choice(["set", "set", "set", "delete", "swap"])
            if action == "delete":
                del parent[p[-1]]
            elif action == "swap" and isinstance(parent, list) and len(parent) > 1:
                j = rnd.randrange(len(parent))
                parent[p[-1]], parent[j] = parent[j], parent[p[-1]]
            else:
                parent[p[-1]] = rnd.choice(junk)
        path = write(tmp_path, bad, name=f"r{i}.json")
        try:
            m = GradientBoosting.load(path)
        except ValueError as exc:
            assert str(exc) == BAD_MODEL, i
            continue
        except Exception as exc:                                                # noqa: BLE001
            pytest.fail(f"mutation {i} escaped as {type(exc).__name__}: {exc}")
        out = m.predict_raw(X[:3])
        assert out.shape == (3,)


@pytest.mark.filterwarnings("ignore:overflow")
def test_loaded_model_with_valid_but_weird_numbers_cannot_crash_scoring(good, tmp_path):
    d, X = good
    bad = copy.deepcopy(d)
    huge = copy.deepcopy(d)
    huge["trees"][0]["value"] = [1e308] * len(huge["trees"][0]["value"])
    with pytest.raises(ValueError):                # beyond the bound of 1e6: refused
        GradientBoosting.load(write(tmp_path, huge))
    bad["trees"][0]["value"] = [1e6] * len(bad["trees"][0]["value"])
    bad["trees"][1]["value"] = [1e6] * len(bad["trees"][1]["value"])
    m = GradientBoosting.load(write(tmp_path, bad))
    p = m.predict_proba(X[:3].tolist())          # sum overflows to inf internally; sigmoid is clipped
    assert all(0 <= v <= 1 for v in p)


def test_registry_gives_fixed_text_for_the_same_hostile_files(tmp_path):
    for raw in (b"", b"[1]", b'{"model_type": "pickle"}', b"\xff"):
        p = write(tmp_path, None, raw=raw)
        with pytest.raises(ValueError) as err:
            load_model(p)
        assert str(err.value) == UNKNOWN


def test_registry_gbm_marker_with_bad_body_gives_bad_model_text(tmp_path):
    p = write(tmp_path, {"model_type": "gbm"})
    with pytest.raises(ValueError) as err:
        load_model(p)
    assert str(err.value) == BAD_MODEL


def test_registry_broken_naive_bayes_file_is_a_value_error(tmp_path):
    p = write(tmp_path, None, raw=b'{"model_type": "naive_bayes", "x": 1}')
    with pytest.raises(ValueError):
        load_model(p)
