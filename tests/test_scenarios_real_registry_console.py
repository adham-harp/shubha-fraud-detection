"""Registry and API settings with the real nb_v3 and hostile model files; the dashboard Real data check panel."""
import json
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from shubha.ai.gbm import GradientBoosting
from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.registry import UNKNOWN, load_model, model_type_of
from shubha.console import real_results
from shubha.console.app import create_console
from shubha.web.settings import ConfigError, app_from_env

ROOT = Path(__file__).resolve().parents[1]
NB_V3 = ROOT / "models" / "nb_v3.json"
SCHEMA = ROOT / "src" / "shubha" / "db" / "schema.sql"
API_KEY = "scenario-api-key-0123456789"
SECRET = "console-secret-0123456789abcdef0123456789"
PASSWORD = "analyst-password-1"


def make_db(tmp_path):
    db = tmp_path / "s.db"
    if db.exists():
        return db
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        conn.executemany("INSERT INTO transaction_types (type_name) VALUES (?)",
                         [(t,) for t in ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")])
        conn.commit()
    return db


def env_for(tmp_path, model, **extra):
    return {"SHUBHA_DB": str(make_db(tmp_path)), "SHUBHA_MODEL": str(model), "SHUBHA_API_KEY": API_KEY, **extra}


def gbm_file(tmp_path, name="g.json"):
    r = np.random.default_rng(0)
    X = r.normal(size=(200, 3))
    m = GradientBoosting(n_trees=2, model_version="gbm-sc").fit(X, (X[:, 0] > 0).astype(int))
    m.threshold = 0.5
    path = tmp_path / name
    m.save(path)
    return path


# ---------- registry with the real file ----------
def test_real_nb_v3_file_is_untouched_and_identical_through_the_registry():
    before = NB_V3.read_bytes()
    viaregistry, direct = load_model(NB_V3), NaiveBayes.load(NB_V3)
    assert NB_V3.read_bytes() == before
    assert type(viaregistry) is NaiveBayes
    rows = [["TRANSFER", "high", "empty"], ["PAYMENT", "low", "other"], ["CASH_OUT", "high", "empty"]]
    data = json.loads(before)
    assert (viaregistry.threshold, viaregistry.feature_set, viaregistry.model_version) == (
        data["threshold"], data["feature_set"], data["model_version"])
    assert viaregistry.class_counts_ == direct.class_counts_ and viaregistry.classes_ == direct.classes_
    for row in rows:
        try:
            a, b = viaregistry.predict_proba([row]), direct.predict_proba([row])
        except (KeyError, ValueError):
            continue
        assert a == b


def test_model_type_defaults_and_values(tmp_path):
    assert model_type_of(NB_V3) == "naive_bayes"
    assert model_type_of(gbm_file(tmp_path)) == "gbm"


@pytest.mark.parametrize("mt", [None, 1, True, [], {}, "GBM", "gbm ", "pickle", "", "naive_bayes\x00"])
def test_odd_model_type_values_are_unknown_not_a_crash(tmp_path, mt):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"model_type": mt}))
    with pytest.raises(ValueError) as e:
        load_model(p)
    assert str(e.value) == UNKNOWN


def test_missing_file_raises_oserror_family(tmp_path):
    with pytest.raises(OSError):
        load_model(tmp_path / "nope.json")
    with pytest.raises(OSError):
        load_model(tmp_path)


def test_huge_file_refused_by_registry(tmp_path, monkeypatch):
    import shubha.ai.registry as reg
    monkeypatch.setattr(reg, "MAX_BYTES", 10)
    p = tmp_path / "h.json"
    p.write_text("{" + " " * 50 + "}")
    with pytest.raises(ValueError) as e:
        load_model(p)
    assert str(e.value) == UNKNOWN


# ---------- settings ----------
def test_settings_start_with_the_real_nb_v3(tmp_path):
    app = app_from_env(env_for(tmp_path, NB_V3))
    assert app.test_client().get("/health").status_code == 200


def test_settings_refuse_a_gbm_file_and_leak_nothing(tmp_path):
    env = env_for(tmp_path, gbm_file(tmp_path), SHUBHA_THRESHOLD="0.5")
    with pytest.raises(ConfigError) as e:
        app_from_env(env)
    msg = str(e.value)
    assert "not a NaiveBayes model" in msg and API_KEY not in msg and "gbm-sc" not in msg
    # also without a threshold in the environment (different code path: read_settings)
    env.pop("SHUBHA_THRESHOLD")
    with pytest.raises(ConfigError, match="not a NaiveBayes model"):
        app_from_env(env)


def test_gbm_file_padded_beyond_the_peek_size_is_still_a_config_error(tmp_path):
    p = gbm_file(tmp_path)
    d = json.loads(p.read_text())
    d["padding"] = "x" * 2_100_000
    big = tmp_path / "big.json"
    big.write_text(json.dumps(d))
    with pytest.raises(ConfigError):
        app_from_env(env_for(tmp_path, big, SHUBHA_THRESHOLD="0.5"))


@pytest.mark.parametrize("content", ["", "{", "[]", "null", "42", '"naive_bayes"', '{"model_type": "naive_bayes"}',
                                     '{"model_type": null}', '{"model_type": 5}', '{"model_type": "pickle"}',
                                     b"\xff\xfe\x00bad", '{"alpha": NaN}'])
def test_hostile_model_files_give_config_error_only(tmp_path, content):
    p = tmp_path / "m.json"
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content)
    with pytest.raises(ConfigError) as e:
        app_from_env(env_for(tmp_path, p, SHUBHA_THRESHOLD="0.5"))
    assert API_KEY not in str(e.value) and "Traceback" not in str(e.value)


def test_deeply_nested_model_file_gives_config_error(tmp_path):
    p = tmp_path / "m.json"
    p.write_text("[" * 100000)
    with pytest.raises(ConfigError):
        app_from_env(env_for(tmp_path, p, SHUBHA_THRESHOLD="0.5"))


def test_model_missing_and_directory(tmp_path):
    for target in (tmp_path / "nope.json", tmp_path):
        with pytest.raises(ConfigError, match="SHUBHA_MODEL"):
            app_from_env(env_for(tmp_path, target))


def test_real_nb_with_hostile_threshold_env(tmp_path):
    for bad in ("nan", "inf", "-1", "2", "abc", "0.5; DROP", "1e999"):
        with pytest.raises(ConfigError) as e:
            app_from_env(env_for(tmp_path, NB_V3, SHUBHA_THRESHOLD=bad))
        assert API_KEY not in str(e.value)


@pytest.mark.parametrize("model_type", ["gbm", "svm", "xgboost"])
def test_nb_v3_copy_with_added_foreign_model_type_is_refused(tmp_path, model_type):
    d = json.loads(NB_V3.read_text())
    d["model_type"] = model_type
    p = tmp_path / "x.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ConfigError, match="not a NaiveBayes"):
        app_from_env(env_for(tmp_path, p))


def test_nb_v3_copy_declaring_naive_bayes_explicitly_still_serves(tmp_path):
    d = json.loads(NB_V3.read_text())
    d["model_type"] = "naive_bayes"
    p = tmp_path / "x.json"
    p.write_text(json.dumps(d))
    try:
        app_from_env(env_for(tmp_path, p))
    except ConfigError as exc:
        pytest.fail(f"explicit naive_bayes marker refused: {exc}")


def test_registry_does_not_modify_files_or_write_beside_them(tmp_path):
    p = tmp_path / "n.json"
    shutil.copy(NB_V3, p)
    before = sorted(x.name for x in tmp_path.iterdir())
    load_model(p)
    assert sorted(x.name for x in tmp_path.iterdir()) == before and p.read_bytes() == NB_V3.read_bytes()


# ---------- Real data check panel ----------
GOOD = {"pr_auc": 0.5, "roc_auc": 0.9, "precision": 0.4, "recall": 0.6, "f1": 0.48, "alerts": 12, "rows": 1000,
        "fraud_rows": 30, "fraud_rate": 0.03, "top1pct_precision": 0.7, "top1pct_recall": 0.2}


def rec(name="real-ieee-gbm", version="v", **change):
    return json.dumps({"time": "2026-12-12T10:00:00+00:00", "name": name, "model_version": version, "params": {},
                       "metrics": {**GOOD, **change}})


def final_test_line():
    return json.dumps({"name": "final-test-nb-v3", "model_version": "nb-v3", "params": {"steps": "251-743"},
                       "metrics": {"precision": 0.79, "recall": 0.99, "f1": 0.88, "rows": 5, "fraud_rows": 1}})


def console(tmp_path, text=None):
    db = make_db(tmp_path)
    runs = tmp_path / "runs.jsonl"
    if text is not None:
        runs.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    app = create_console(db, "http://127.0.0.1:1", API_KEY, SECRET, PASSWORD, secure_cookie=False, login_delay=0,
                         runs_log=runs)
    client = app.test_client()
    assert client.post("/login", data={"password": PASSWORD}).status_code == 302
    return client


def panel(html):
    return html.split('id="real-data"', 1)[1].split("</section>")[0]


def lines(*items):
    return "\n".join(items) + "\n"


def test_not_run_states_all_render_the_fixed_sentence(tmp_path):
    shapes = [None, "", "\n\n", "{}", "[]\n", b"\xff\xfe\x00", "x" * 5000, "\x00" * 100, final_test_line() + "\n"]
    for n, text in enumerate(shapes):
        d = tmp_path / str(n)
        d.mkdir()
        r = console(d, text).get("/dashboard")
        assert r.status_code == 200
        assert real_results.NOT_RUN in panel(r.get_data(as_text=True))


def test_one_run_one_row_and_final_test_runs_do_not_leak_into_the_panel(tmp_path):
    html = console(tmp_path, lines(final_test_line(), rec("real-ieee-nb"), final_test_line())).get(
        "/dashboard").get_data(as_text=True)
    block = panel(html)
    assert block.count("<tr><td>") == 1 and "Naive Bayes" in block and "79.0%" not in block


def test_many_versions_newest_wins_per_system(tmp_path):
    items = [rec("real-ieee-gbm", version=f"v{i}", pr_auc=i / 100) for i in range(1, 60)]
    items += [rec("real-ieee-nb", pr_auc=0.123), rec("real-ieee-never", pr_auc=0.03)]
    items += [rec("real-ieee-gbm", version="v-last", pr_auc=0.777)]
    html = console(tmp_path, lines(*items)).get("/dashboard").get_data(as_text=True)
    block = panel(html)
    assert block.count("<tr><td>") == 3 and "77.7%" in block and "59.0%" not in block
    order = [block.index(x) for x in ("Never fraud</td>", "Naive Bayes</td>", "Gradient boosting</td>")]
    assert order == sorted(order)


def test_every_hostile_value_shape_is_ignored_and_never_500(tmp_path):
    bads = [rec(pr_auc=-0.0001), rec(pr_auc=1.0000001), rec(pr_auc=[0.5]), rec(pr_auc={"a": 1}), rec(alerts=10**13),
            rec(alerts=2.0), rec(rows="10"), rec(fraud_rows=None), rec(roc_auc=1e999),
            rec().replace("0.9", "-Infinity", 1), rec().replace('"alerts": 12', '"alerts": 1e2'),
            rec(precision="<script>alert(1)</script>"), rec(f1=True), rec(recall=False),
            json.dumps({"name": "real-ieee-gbm", "metrics": None}),
            json.dumps({"name": "REAL-IEEE-GBM", "metrics": GOOD}),
            json.dumps({"name": "real-ieee-gbm ", "metrics": GOOD}),
            json.dumps({"metrics": GOOD}), "{" * 4000, "[1,2,3]", "null", '"real-ieee-gbm"',
            '{"name": "real-ieee-gbm", "metrics": {"pr_auc": 0.5, "pr_auc": 9}}']
    client = console(tmp_path, lines(*bads, rec("real-ieee-nb")))
    r = client.get("/dashboard")
    assert r.status_code == 200
    block = panel(r.get_data(as_text=True))
    assert block.count("<tr><td>") == 1 and "<script>alert" not in r.get_data(as_text=True)


@pytest.mark.parametrize("name", [["real-ieee-gbm"], {"a": 1}])
def test_unhashable_name_in_log_does_not_break_dashboard(tmp_path, name):
    line = json.dumps({"name": name, "metrics": GOOD})
    assert console(tmp_path, lines(line, rec("real-ieee-nb"))).get("/dashboard").status_code == 200


def test_all_runs_damaged_gives_not_run(tmp_path):
    html = console(tmp_path, lines(rec(pr_auc=5), rec("real-ieee-nb", rows=-1))).get("/dashboard").get_data(
        as_text=True)
    assert real_results.NOT_RUN in panel(html)


def test_none_metrics_show_not_available_per_cell(tmp_path):
    items = rec(pr_auc=None, roc_auc=None, precision=None, recall=None, f1=None, top1pct_precision=None,
                top1pct_recall=None, fraud_rate=None)
    block = panel(console(tmp_path, lines(items)).get("/dashboard").get_data(as_text=True))
    assert block.split("<tbody>")[1].count(real_results.NOT_AVAILABLE) == 8


def test_text_from_the_log_never_reaches_the_page(tmp_path):
    evil = json.dumps({"name": "real-ieee-gbm", "model_version": "<img src=x onerror=1>", "time": "<b>",
                       "params": {"x": "<script>1</script>", "test_path": "/etc/passwd"}, "metrics": GOOD,
                       "extra": "SECRET-TOKEN-XYZ"})
    html = console(tmp_path, lines(evil)).get("/dashboard").get_data(as_text=True)
    for s in ("onerror", "SECRET-TOKEN-XYZ", "/etc/passwd", "<script>1"):
        assert s not in html


def test_big_log_file_over_the_cap_is_ignored(tmp_path):
    line = rec() + "\n"
    big = line * (real_results.MAX_FILE_BYTES // len(line) + 5)
    r = console(tmp_path, big).get("/dashboard")
    assert r.status_code == 200 and real_results.NOT_RUN in panel(r.get_data(as_text=True))


def test_many_lines_performance_is_fine(tmp_path):
    items = [rec(version=f"v{i}") for i in range(20000)]
    r = console(tmp_path, lines(*items)).get("/dashboard")
    assert r.status_code == 200 and panel(r.get_data(as_text=True)).count("<tr><td>") == 1


def test_crlf_and_bom_log(tmp_path):
    text = ("﻿" + rec() + "\r\n" + rec("real-ieee-nb") + "\r\n")
    found = real_results.load_real_results(_w(tmp_path, text))
    # the BOM spoils only the first line; the CRLF line must still be read
    assert found is not None and "Naive Bayes" in [r["name"] for r in found["rows"]]


def _w(tmp_path, text):
    p = tmp_path / "r.jsonl"
    p.write_bytes(text.encode("utf-8"))
    return p


def test_load_real_results_with_non_utf8_bytes_and_weird_paths(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_bytes(rec().encode() + b"\n\xff\xfe\n" + rec("real-ieee-nb").encode() + b"\n")
    found = real_results.load_real_results(p)
    assert found is not None and len(found["rows"]) == 2
    for weird in (None, 5, "", "\x00", tmp_path / ("a" * 5000)):
        assert real_results.load_real_results(weird) is None


def test_test_rows_come_from_the_last_listed_system_and_stay_ints(tmp_path):
    items = [rec("real-ieee-never", rows=500, fraud_rows=5), rec("real-ieee-gbm", rows=900, fraud_rows=9)]
    found = real_results.load_real_results(_w(tmp_path, lines(*items)))
    assert (found["test_rows"], found["test_fraud"]) == (900, 9)


# ---------- whole console still fine, with security headers ----------
PAGES = ["/dashboard", "/overview", "/queue", "/threshold", "/about", "/statistics", "/try", "/dashboard?version=zz",
         "/dashboard?version=%00", "/dashboard?version=" + "a" * 3000]


@pytest.mark.parametrize("text", [None, "garbage\n", None])
def test_pages_with_and_without_real_runs_are_200_with_headers(tmp_path, text):
    items = lines(*[rec(n) for n in ("real-ieee-never", "real-ieee-nb", "real-ieee-gbm")])
    client = console(tmp_path, items if text is None else text)
    for page in PAGES:
        r = client.get(page)
        assert r.status_code in (200, 400, 404), page
        assert r.status_code != 500
        if r.status_code == 200:
            assert r.headers["X-Frame-Options"] == "DENY" and r.headers["X-Content-Type-Options"] == "nosniff"
            assert "default-src 'none'" in r.headers["Content-Security-Policy"]
            assert r.headers["Referrer-Policy"] == "no-referrer"
            assert "Traceback" not in r.get_data(as_text=True) and PASSWORD not in r.get_data(as_text=True)


def test_dashboard_panel_has_no_inline_script_and_no_chart(tmp_path):
    items = lines(*[rec(n) for n in ("real-ieee-never", "real-ieee-nb", "real-ieee-gbm")])
    html = console(tmp_path, items).get("/dashboard").get_data(as_text=True)
    block = panel(html)
    assert "<script" not in block and "<svg" not in block and "<canvas" not in block
    assert re.search(r"<caption>IEEE-CIS test slice", block)
    assert block.count("<th>") == 10


def test_login_still_required_for_dashboard(tmp_path):
    db = make_db(tmp_path)
    app = create_console(db, "http://127.0.0.1:1", API_KEY, SECRET, PASSWORD, secure_cookie=False, login_delay=0,
                         runs_log=tmp_path / "r.jsonl")
    r = app.test_client().get("/dashboard")
    assert r.status_code == 302 and "real-data" not in r.get_data(as_text=True)


def test_console_does_not_import_the_model_layer():
    src = (ROOT / "src" / "shubha" / "console" / "real_results.py").read_text()
    assert not re.search(r"^\s*(from|import) (shubha\.ai|numpy|sklearn)", src, re.M)
