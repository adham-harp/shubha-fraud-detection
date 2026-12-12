"""The Real data check block on the dashboard: the not-run state, a logged run, hostile log lines."""
import json
import re
from pathlib import Path

import pytest

from shubha.console import real_results
from tests.test_console import build_db, login, make_console
from tests.test_dashboard import make_specs

GOOD = {"pr_auc": 0.5, "roc_auc": 0.9, "precision": 0.4, "recall": 0.6, "f1": 0.48, "alerts": 12, "rows": 1000,
        "fraud_rows": 30, "fraud_rate": 0.03, "top1pct_precision": 0.7, "top1pct_recall": 0.2}


def line(name="real-ieee-gbm", **change):
    return json.dumps({"time": "2026-12-12T10:00:00+00:00", "name": name, "model_version": "v", "params": {},
                       "metrics": {**GOOD, **change}})


def page(tmp_path, text=None):
    db = tmp_path / "d.db"
    build_db(db, make_specs(7))
    runs = tmp_path / "runs.jsonl"
    if text is not None:
        runs.write_text(text, encoding="utf-8")
    client = make_console(db, runs_log=runs)
    login(client)
    return client.get("/dashboard?version=nb-t1").get_data(as_text=True)


def test_page_renders_the_fixed_not_run_sentence_without_any_ieee_run(tmp_path):
    for n, text in enumerate((None, "", "garbage\n")):
        (tmp_path / str(n)).mkdir()
        html = page(tmp_path / str(n), text)
        assert "Real data check" in html and real_results.NOT_RUN in html
        assert "PR-AUC" not in html.split("Real data check", 1)[1].split("</section>")[0].replace(
            "PR-AUC is average precision", "")


def test_a_logged_run_shows_in_a_table_only(tmp_path):
    html = page(tmp_path, "\n".join([line("real-ieee-never", pr_auc=0.03), line("real-ieee-nb"), line()]) + "\n")
    block = html.split('id="real-data"', 1)[1].split("</section>")[0]
    assert "Gradient boosting" in block and "Naive Bayes" in block and "Never fraud" in block
    assert "50.0%" in block and "<svg" not in block and real_results.NOT_RUN not in block


def test_undefined_values_show_as_not_available(tmp_path):
    html = page(tmp_path, line(precision=None, pr_auc=None))
    assert real_results.NOT_AVAILABLE in html.split('id="real-data"', 1)[1]


@pytest.mark.parametrize("bad", [
    line(pr_auc=1.5), line(pr_auc=True), line(pr_auc="0.5"), line(alerts=-1), line(rows=1.5), line(rows=10**13),
    line().replace("0.5", "NaN", 1), line().replace("0.5", "Infinity", 1), '{"name": "real-ieee-gbm"}',
    '{"name": "real-ieee-gbm", "metrics": 5}', "[1]", "[" * 5000, line(name="real-ieee-other"),
])
def test_hostile_lines_are_ignored(tmp_path, bad):
    assert real_results.load_real_results(_write(tmp_path, bad + "\n")) is None
    good = line("real-ieee-nb")
    found = real_results.load_real_results(_write(tmp_path, bad + "\n" + good + "\n"))
    assert [r["name"] for r in found["rows"]] == ["Naive Bayes"]


def _write(tmp_path, text):
    p = tmp_path / "r.jsonl"
    p.write_text(text, encoding="utf-8")
    return p


def test_missing_folder_and_oversize_file_give_none(tmp_path, monkeypatch):
    assert real_results.load_real_results(tmp_path / "nope") is None
    assert real_results.load_real_results(tmp_path) is None
    monkeypatch.setattr(real_results, "MAX_FILE_BYTES", 5)
    assert real_results.load_real_results(_write(tmp_path, line())) is None


def test_newest_run_of_a_system_wins_and_text_never_comes_from_the_file(tmp_path):
    first = line(pr_auc=0.1)
    second = json.dumps({"name": "real-ieee-gbm", "model_version": "<script>x</script>", "params": {"a": "<b>"},
                         "metrics": {**GOOD, "pr_auc": 0.25}})
    found = real_results.load_real_results(_write(tmp_path, first + "\n" + second + "\n"))
    assert found["rows"][0]["cells"][0] == "25.0%"
    assert "<script>" not in json.dumps(found)


def test_template_text_has_no_hard_coded_ieee_digits():
    text = (Path(__file__).resolve().parents[1] / "src/shubha/console/templates/dashboard.html").read_text(
        encoding="utf-8")
    block = text.split('id="real-data"', 1)[1].split("</section>")[0]
    plain = re.sub(r"\{[{%].*?[}%]\}|<[^>]+>|aria-label=\"[^\"]*\"", "", block).replace("F1", "")
    assert not re.search(r"\d", plain)


def test_repeat_flag_and_a_system_logged_twice_both_raise_the_several_note(tmp_path):
    plain = [line("real-ieee-never"), line("real-ieee-nb"), line()]
    assert real_results.load_real_results(_write(tmp_path, "\n".join(plain) + "\n"))["several"] is False
    twice = plain + [line()]
    assert real_results.load_real_results(_write(tmp_path, "\n".join(twice) + "\n"))["several"] is True
    flagged = json.loads(plain[2])
    flagged["params"] = {"repeat": True}
    found = real_results.load_real_results(_write(tmp_path, "\n".join(plain[:2] + [json.dumps(flagged)]) + "\n"))
    assert found["several"] is True


def test_cli_repeat_run_is_marked_and_the_page_shows_the_note(tmp_path):
    from shubha.ai.train_real import main
    from tests.ieee_fixture import make_ieee

    t, i = make_ieee(tmp_path, n=800, name="rp")
    runs = tmp_path / "runs.jsonl"
    base = ["--dataset", "ieee-cis", "--transaction", str(t), "--identity", str(i), "--version", "gbm-rp",
            "--runs", str(runs), "--n-trees", "5", "--max-depth", "2"]
    assert main(base + ["--out", str(tmp_path / "gbm_one.json")]) == 0
    assert main(base + ["--out", str(tmp_path / "gbm_two.json"), "--allow-repeat"]) == 0
    records = [json.loads(x) for x in runs.read_text().splitlines()]
    assert [r["params"]["repeat"] for r in records] == [False] * 3 + [True] * 3
    assert [r["params"]["test_scored_once"] for r in records] == [True] * 3 + [False] * 3
    assert json.loads((tmp_path / "gbm_two.report.json").read_text())["repeat"] is True
    assert real_results.load_real_results(runs)["several"] is True
    db = tmp_path / "d.db"
    build_db(db, make_specs(7))
    client = make_console(db, runs_log=runs)
    login(client)
    html = client.get("/dashboard?version=nb-t1").get_data(as_text=True)
    assert real_results.SEVERAL in html
