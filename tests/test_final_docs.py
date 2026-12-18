"""Checks on the final-submission documents (Shubha-Sim): every relative link and image resolves, the abstract has the
required length, every path in the traceability table exists, the test counts agree, the numbers written in the
documents equal what the project's code produced (experiment log, statistics file), no Arabic script, and no document
names a removed data set or a removed file."""
import json
import re
import sqlite3
from pathlib import Path

import pytest

from shubha import stats_report
from shubha.tracking import load_runs

ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md", ROOT / "data" / "README.md"]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^```.*?^```", re.S | re.M)
INLINE_CODE = re.compile(r"`[^`\n]*`")
ARABIC = re.compile("[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]")
# documents that record how the work was done at the time and may name the data sets removed on 2026-12-18
HISTORICAL = {"progress_log.md", "contributions.md", "ai_use_statement.md", "sim_spec.md", "sim_rules.md",
              "data_split.md", "number_audit.md", "peer_evaluation_template.md"}


CURRENT_DOCS = [p for p in DOC_FILES if p.name not in HISTORICAL]


def relative_targets(path):
    """The relative link and image targets of a markdown file (code blocks and inline code are ignored)."""
    text = INLINE_CODE.sub("", FENCE.sub("", path.read_text(encoding="utf-8")))
    for target in LINK.findall(text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        yield target.split("#")[0].split("?")[0]


def doc_text(name):
    return (ROOT / "docs" / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("doc", DOC_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_relative_link_and_image_resolves(doc):
    missing = [t for t in relative_targets(doc) if t and not (doc.parent / t).exists()]
    assert not missing, f"{doc.name} links to files that do not exist: {missing}"


def test_the_abstract_has_exactly_150_words():
    text = doc_text("final_report.md")
    abstract = text.split("## 2 Abstract")[1].split("## 3 Introduction")[0].strip()
    assert len(abstract.split()) == 150


def test_the_report_marks_what_the_team_must_fill_in():
    assert "[to be filled by the team]" in doc_text("final_report.md")


def test_every_path_in_the_traceability_table_exists():
    doc = ROOT / "docs" / "traceability.md"
    targets = [t for t in relative_targets(doc) if t]
    assert len(targets) > 40
    assert all((doc.parent / t).exists() for t in targets)


def test_every_requirement_has_code_and_tests_in_the_traceability_table():
    table = doc_text("traceability.md")
    required = re.findall(r"(?m)^\| ((?:N?FR)\d+) \|", doc_text("requirements.md"))
    assert len(required) == 22
    for requirement in required:
        row = re.search(rf"(?m)^\| {requirement} \|(.*)$", table)
        assert row, f"{requirement} is not in docs/traceability.md"
        targets = re.findall(r"\]\((\.\./[^)]+)\)", row.group(1))
        assert any(target.startswith("../tests/") for target in targets), f"{requirement} names no test file"
        assert any(not target.startswith("../tests/") for target in targets), f"{requirement} names no code file"


def test_the_report_stylesheet_and_figures_are_small_and_present():
    assert (ROOT / "docs" / "report.css").exists()
    figures = sorted((ROOT / "docs" / "figures").glob("*.png"))
    assert figures
    assert all(f.stat().st_size < 600_000 for f in figures)


def test_every_figure_in_the_figures_folder_is_used_by_a_document():
    texts = "\n".join(path.read_text(encoding="utf-8") for path in DOC_FILES)
    unused = [f.name for f in (ROOT / "docs" / "figures").glob("*.png") if f"figures/{f.name}" not in texts]
    assert not unused, f"figure files that no document uses: {unused}"


# ---------- the test counts written in the documents must agree with each other ----------

SUMMARY = re.compile(r"(\d[\d,]*) passed, (\d+) skipped, (\d+) xfailed")
STALE_COUNTS = ("3,926", "3926", "6,459", "6459", "7,071", "7071")   # counts of earlier runs: they must not survive


def stated_runs(name):
    """The (passed, skipped, xfailed) triples that a document states, as integers."""
    return [tuple(int(part.replace(",", "")) for part in match) for match in SUMMARY.findall(doc_text(name))]


def test_the_number_audit_states_one_full_run():
    runs = stated_runs("number_audit.md")
    assert len(runs) == 1 and runs[0][0] > 1000


@pytest.mark.parametrize("name", ["final_report.md", "traceability.md", "ai_use_statement.md"])
def test_every_document_states_the_passed_count_of_the_number_audit(name):
    audited = stated_runs("number_audit.md")[0]
    stated = stated_runs(name)
    assert stated, f"{name} does not state the result of the full run"
    assert all(run == audited for run in stated), (name, stated, audited)


def test_the_stale_test_count_appears_nowhere_in_the_documents():
    for path in sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md", ROOT / "ROADMAP.md"]:
        text = path.read_text(encoding="utf-8")
        assert not any(stale in text for stale in STALE_COUNTS), path.name


def test_the_number_of_test_files_in_the_documents_is_the_real_one():
    real = len(list((ROOT / "tests").glob("test_*.py")))
    audit = re.search(r"(?m)^\| Test files \|.*\| (\d+) \|$", doc_text("number_audit.md"))
    assert audit and int(audit.group(1)) == real
    for name in ("final_report.md", "traceability.md", "number_audit.md"):
        counts = {int(n) for n in re.findall(r"(\d+) test files", doc_text(name))}
        assert counts == {real}, (name, counts, real)


def test_the_requirement_counts_in_the_documents_are_the_real_ones():
    requirements = doc_text("requirements.md")
    counts = {kind: len(re.findall(rf"(?m)^\| {kind}\d+ \|", requirements)) for kind in ("FR", "NFR", "UC")}
    assert counts == {"FR": 14, "NFR": 8, "UC": 9}
    assert "14 functional requirements and 8 non-functional" in doc_text("final_report.md")
    assert "14, 8, 9" in doc_text("number_audit.md")


# ---------- the language and the data: English only, one data set ----------

@pytest.mark.parametrize("doc", DOC_FILES + [ROOT / "CLAUDE.md"], ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_arabic_script_in_a_document(doc):
    assert not ARABIC.search(doc.read_text(encoding="utf-8")), doc.name


@pytest.mark.parametrize("doc", CURRENT_DOCS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_a_current_document_names_no_removed_data_set(doc):
    text = doc.read_text(encoding="utf-8")
    for word in ("PaySim", "paysim", "IEEE-CIS", "Kaggle", "gradient boosting", "SMOTE", "nb_v3", "nb-v3"):
        assert word not in text, f"{doc.name} mentions {word!r}: the project uses only Shubha-Sim"


REMOVED_DOCS = ("real_data.md", "feature_search.md", "experiments.md", "results.md", "extras.md")
PROJECT_PATH = re.compile(r"`((?:src|tests|docs|models|experiments|notebooks)/[A-Za-z0-9_./-]+)`")


@pytest.mark.parametrize("doc", CURRENT_DOCS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_project_path_written_in_a_current_document_exists(doc):
    text = FENCE.sub("", doc.read_text(encoding="utf-8"))
    missing = [path for path in sorted(set(PROJECT_PATH.findall(text))) if not (ROOT / path.rstrip("/")).exists()]
    assert not missing, f"{doc.name} names files that do not exist: {missing}"
    for removed in REMOVED_DOCS:
        assert not re.search(rf"(?<![A-Za-z_]){re.escape(removed)}", text), f"{doc.name} names the removed {removed}"
    assert not re.search(r"(?<![A-Za-z_])rules\.md", text), f"{doc.name} names the removed rules.md (use sim_rules.md)"


# ---------- the numbers in the documents must equal what the code produced ----------

def pct(value):
    return f"{100 * value:.2f}%"


def logged(name):
    """The one run of this name in the experiment log."""
    return next(r for r in load_runs(ROOT / "experiments" / "runs.jsonl") if r["name"] == name)


def final_run(range_text):
    runs = [r for r in load_runs(ROOT / "experiments" / "runs.jsonl")
            if r["name"] == "final-test-nb-v4" and range_text in r["params"]["range"]]
    assert len(runs) == 1, range_text
    return runs[0]["metrics"]


def test_the_held_out_results_in_the_readme_and_the_report_equal_the_experiment_log():
    held = final_run("held-out")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    report = doc_text("final_report.md")
    for label, metrics in (("Rules only (3 rules)", held["rules_only"]), ("Naive Bayes nb-v4", held)):
        row = f"| {label} | {pct(metrics['precision'])} | {pct(metrics['recall'])} | {pct(metrics['f1'])} |"
        assert row in readme, row
    for label, metrics in (("Rules only", held["rules_only"]), ("**nb-v4** (13 features, threshold 0.9)", held),
                           ("NB or rules", held["nb_or_rules"])):
        row = (f"| {label} | {metrics['tp']:,} | {metrics['fp']:,} | {metrics['fn']:,} | {pct(metrics['precision'])} | "
               f"{pct(metrics['recall'])} | {pct(metrics['f1'])} |")
        assert row in report, row
    positives = held["tp"] + held["fn"]
    assert f"| Never fraud | 0 | 0 | {positives:,} | n/a | 0.00% | 0.00% |" in report
    rows = held["tp"] + held["fp"] + held["fn"] + held["tn"]
    assert f"{rows:,} rows, {positives:,} fraud" in report and f"{rows:,} rows, {positives:,} fraud" in readme


def test_the_whole_test_set_results_and_the_validation_table_in_the_report_equal_the_log():
    whole = final_run("all steps")
    report = doc_text("final_report.md")
    rows = whole["tp"] + whole["fp"] + whole["fn"] + whole["tn"]
    positives = whole["tp"] + whole["fn"]
    for text in (f"{rows:,} rows, {positives:,} fraud", f"precision {pct(whole['precision'])}, recall "
                 f"{pct(whole['recall'])} and F1 {pct(whole['f1'])} with {whole['fp']:,} false alarms",
                 f"precision {pct(whole['rules_only']['precision'])}, recall {pct(whole['rules_only']['recall'])} and "
                 f"F1 {pct(whole['rules_only']['f1'])}"):
        assert text in report, text
    validation = logged("validation-nb-v4")
    for row in validation["metrics"]["table"]:
        line = f"| {row['threshold']} | {pct(row['precision'])} | {pct(row['recall'])} | {pct(row['f1'])} |"
        assert line in report, line
    best = validation["metrics"]
    for key in ("tp", "fp", "fn"):
        assert f"{best[key]:,}" in report


def test_the_abstract_and_the_readme_quote_the_logged_held_out_numbers():
    held = final_run("held-out")
    abstract = doc_text("final_report.md").split("## 2 Abstract")[1].split("## 3 Introduction")[0]
    for text in (f"precision {pct(held['precision'])}", f"recall {pct(held['recall'])}", f"F1 {pct(held['f1'])}",
                 f"{pct(held['rules_only']['f1'])} F1 for the rules alone"):
        assert text in abstract, text


def test_the_error_analysis_confusion_matrix_equals_the_validation_run():
    validation = logged("validation-nb-v4")["metrics"]
    text = (ROOT / "docs" / "error_analysis_tables.md").read_text(encoding="utf-8")
    for key, tag in (("tp", "TP"), ("fp", "FP"), ("fn", "FN"), ("tn", "TN")):
        assert f"{validation[key]:,} ({tag})" in text, key
    rows = sum(validation[k] for k in ("tp", "fp", "fn", "tn"))
    assert f"| Validation rows analysed | {rows:,} |" in text


def test_the_timing_in_the_report_equals_the_logged_run():
    run = logged("nfr4-timing")["metrics"]
    report = doc_text("final_report.md")
    assert run["meets_nfr4"] is True and run["n"] == 2000
    assert (f"a mean of {run['mean_s'] * 1000:.2f} ms (95th percentile {run['p95_s'] * 1000:.2f} ms, maximum "
            f"{run['max_s'] * 1000:.2f} ms) over {run['n']:,} requests") in report


def statistics_document():
    return json.loads((ROOT / "src" / "shubha" / "console" / "data" / "statistics.json").read_text(encoding="utf-8"))


def test_the_statistics_tables_are_the_tables_of_the_statistics_file():
    """docs/statistics_tables.md is what `stats_report --markdown` writes from statistics.json (the date is ignored)."""
    saved = (ROOT / "docs" / "statistics_tables.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    fresh = stats_report.render_markdown(statistics_document())
    assert stats_report._without_date(saved) == stats_report._without_date(fresh)


def test_the_statistics_numbers_in_the_report_and_in_statistics_md_come_from_the_statistics_file():
    document = statistics_document()
    welch = document["difference"]["welch"]
    effects = document["difference"]["effect_sizes"]
    chi = document["association"]["chi_square"]
    terms = {t["name"]: t for t in document["regression"]["fit"]["terms"]}
    expected = [f"{welch['t']:.4f}", f"{welch['df']:,.2f}", f"{welch['ratio']:.4f}", f"{welch['ratio_lower']:.4f}",
                f"{welch['ratio_upper']:.4f}", f"{effects['cohens_d']:.4f}", f"{effects['cles']:.4f}",
                f"{effects['rank_biserial']:.4f}", f"{chi['statistic']:,.4f}", f"{chi['min_expected']:,.2f}",
                f"{document['association']['cramers_v']:.4f}",
                f"{document['correlation']['point_biserial']['r']:.4f}",
                f"{document['correlation']['spearman']['r']:.4f}",
                f"{document['regression']['fit']['mcfadden_r2']:.4f}", f"{document['regression']['fit']['aic']:,.4f}"]
    expected += [f"{terms[name]['odds_ratio']:.3f}" for name in
                 ("new_recipient", "new_device", "recipient_reports_1plus", "tx_count_1h_2plus")]
    for name in ("final_report.md", "statistics.md"):
        text = doc_text(name)
        for number in expected:
            assert number in text, f"{name} lacks {number}"
    assert f"{document['meta']['rows']:,} rows" in doc_text("statistics.md")
    assert document["meta"]["sha256"][:12] in doc_text("final_report.md")
    for row in document["intervals"]["wilson"]:
        cells = f"| {row['n']:,} | {row['fraud']:,} | {100 * row['rate']:.2f}% | "
        assert cells in doc_text("final_report.md"), cells


def test_the_feature_tables_agree_with_the_rates_in_the_statistics_file():
    """The fraud rates of the type and new_device bins of docs/features.md equal those of the statistics file."""
    features = doc_text("features.md")
    for row in statistics_document()["rates"]:
        if row["variable"] == "type":
            assert f"| `{row['value']}` | {row['n']:,} | {100 * row['rate']:.1f}% |" in features, row
    mapping = {"known device": "no", "new device": "yes"}
    devices = [r for r in statistics_document()["rates"] if r["variable"] == "new_device"]
    assert len(devices) == 2
    for row in devices:
        assert f"| `{mapping[row['value']]}` | {row['n']:,} | {100 * row['rate']:.1f}% |" in features, row


# ---------- the diagrams and the schema ----------

def test_the_er_diagram_lists_every_column_of_the_schema():
    schema = (ROOT / "src" / "shubha" / "db" / "schema.sql").read_text(encoding="utf-8")
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema)
    diagram = (ROOT / "docs" / "er_diagram.mmd").read_text(encoding="utf-8")
    tables = [name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                                               "AND name NOT LIKE 'sqlite_%'")]
    assert sorted(tables) == sorted(["transaction_types", "accounts", "transactions", "fraud_labels",
                                     "predictions_log"])
    for table in tables:
        block = diagram.split(f"    {table} {{")[1].split("}")[0]
        for _, column, *_ in conn.execute(f"PRAGMA table_info({table})"):
            assert re.search(rf"\b{column}\b", block), f"{table}.{column} is not in docs/er_diagram.mmd"
    conn.close()
