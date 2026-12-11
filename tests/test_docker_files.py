"""The Docker files: Dockerfile, docker-compose.yml, .dockerignore, .env.example, requirements-runtime.txt.

These tests read the files as text, so they run everywhere. The tests that ask `docker compose config` for the
resolved file are skipped when docker (with the compose plugin) is not installed. No test needs a docker daemon.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
REAL_DATA = (ROOT / "docker-compose.real-data.yml").read_text(encoding="utf-8")
DOCKERIGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8")
ENV_EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")
SECRET_NAMES = ("SHUBHA_API_KEY", "SHUBHA_CONSOLE_SECRET", "SHUBHA_CONSOLE_PASSWORD")
MINIMUM_LENGTH = {"SHUBHA_API_KEY": 16, "SHUBHA_CONSOLE_SECRET": 32, "SHUBHA_CONSOLE_PASSWORD": 12}
HAS_COMPOSE = shutil.which("docker") is not None and subprocess.run(
    ["docker", "compose", "version"], capture_output=True).returncode == 0


def instructions(text):
    """Dockerfile lines with continuations joined and comments removed: [(KEYWORD, rest)]."""
    joined = re.sub(r"\\\n", " ", text)
    result = []
    for line in joined.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keyword, _, rest = line.partition(" ")
            result.append((keyword.upper(), rest.strip()))
    return result


def code_lines(text):
    """Lines of a YAML or env file without comments and blank lines."""
    return [line.split(" #")[0].rstrip() for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")]


# ---------------------------------------------------------------- Dockerfile

def test_base_image_is_python_3_12_slim_by_default():
    assert "ARG PYTHON_IMAGE=python:3.12-slim" in DOCKERFILE
    assert ("FROM", "${PYTHON_IMAGE}") in instructions(DOCKERFILE)


def test_the_image_runs_as_a_non_root_user():
    users = [rest for keyword, rest in instructions(DOCKERFILE) if keyword == "USER"]
    assert users, "no USER instruction"
    assert users[-1] not in ("root", "0", "0:0", "root:root")
    assert "useradd" in DOCKERFILE and "--uid 10001" in DOCKERFILE
    assert [i for i, (k, _) in enumerate(instructions(DOCKERFILE)) if k == "USER"][-1] \
        < [i for i, (k, _) in enumerate(instructions(DOCKERFILE)) if k == "CMD"][-1]


def test_only_the_needed_files_are_copied():
    copied = set()
    for keyword, rest in instructions(DOCKERFILE):
        assert keyword != "ADD", "use COPY, not ADD"
        if keyword == "COPY":
            copied.update(rest.split()[:-1])  # every word but the destination
    assert copied == {"requirements-runtime.txt", "constraints.txt", "pyproject.toml", "src", "models/nb_v3.json",
                      "experiments/runs.jsonl"}


def test_the_package_is_installed_for_real_not_editable():
    runs = [rest for keyword, rest in instructions(DOCKERFILE) if keyword == "RUN"]
    installs = [run for run in runs if "pip install" in run]
    assert len(installs) == 2
    assert "pip install -r requirements-runtime.txt -c constraints.txt" in installs[0]
    assert re.search(r"pip install --no-deps -c constraints\.txt \.(\s|$)", installs[1])
    for run in installs:
        assert " -e " not in run and "--editable" not in run
    assert "rm -rf /app/src" in installs[1], "the sources must be removed so only the installed copy is used"
    assert "requirements.txt" not in DOCKERFILE.replace("requirements-runtime.txt", "")


def test_runtime_settings_are_in_the_image_but_no_secret_is():
    env_text = " ".join(rest for keyword, rest in instructions(DOCKERFILE) if keyword == "ENV")
    assert "SHUBHA_RUNS_LOG=/app/experiments/runs.jsonl" in env_text
    assert "SHUBHA_MODEL=/app/models/nb_v3.json" in env_text
    for name in SECRET_NAMES + ("SHUBHA_ALLOW_NO_AUTH", "SHUBHA_CONSOLE_INSECURE_COOKIE"):
        assert name not in DOCKERFILE, f"{name} must not be set in the image"
    assert not re.search(r"(?i)(password|secret|api_key|token)\s*=\s*\S+", DOCKERFILE)


def test_healthcheck_and_one_gunicorn_worker_with_threads():
    assert any(k == "HEALTHCHECK" for k, _ in instructions(DOCKERFILE))
    health = next(rest for k, rest in instructions(DOCKERFILE) if k == "HEALTHCHECK")
    assert "/health" in health and "curl" not in health  # the slim image has no curl
    cmd = next(rest for k, rest in instructions(DOCKERFILE) if k == "CMD")
    assert "gunicorn" in cmd and "shubha.web.wsgi:app" in cmd
    assert '"--workers", "1"' in cmd and '"--threads"' in cmd


def test_demo_data_is_generated_in_the_image_with_a_fixed_seed():
    assert "python -m shubha.demo_data --out /demo/demo.csv --rows 5000 --seed 7" in DOCKERFILE


# ---------------------------------------------------------------- requirements-runtime.txt and constraints.txt

def requirement_names(text):
    names = []
    for line in code_lines(text):
        names.append(re.split(r"[<>=!~ ]", line.strip())[0].lower().replace("_", "-"))
    return names


RUNTIME = (ROOT / "requirements-runtime.txt").read_text(encoding="utf-8")
CONSTRAINTS = (ROOT / "constraints.txt").read_text(encoding="utf-8")


def test_runtime_requirements_have_only_what_the_app_imports():
    names = set(requirement_names(RUNTIME))
    assert names == {"flask", "numpy", "pandas", "scipy", "gunicorn"}
    for dev_only in ("pytest", "nbclient", "ipykernel", "matplotlib", "seaborn", "scikit-learn", "statsmodels"):
        assert dev_only not in names


def test_every_third_party_import_of_the_package_is_in_the_runtime_requirements():
    allowed = {"flask", "werkzeug", "numpy", "pandas", "scipy", "shubha"}
    import ast

    imported = set()
    for path in (ROOT / "src" / "shubha").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported.add(node.module.split(".")[0])
    third_party = {name for name in imported if name not in sys.stdlib_module_names}
    # statsmodels is imported lazily by shubha.stats for the offline regression only; the image does not install it
    # and nothing the API or console loads may import it (the next test checks that for the console).
    users = [str(path.relative_to(ROOT)) for path in (ROOT / "src" / "shubha").rglob("*.py")
             if "statsmodels" in path.read_text(encoding="utf-8") and re.search(r"^\s*(import|from) statsmodels",
             path.read_text(encoding="utf-8"), re.M)]
    assert users == [str(Path("src/shubha/stats.py"))], users
    third_party.discard("statsmodels")
    assert third_party <= allowed, f"not in requirements-runtime.txt: {sorted(third_party - allowed)}"


def test_constraints_pin_every_runtime_package_exactly():
    pins = {}
    for line in code_lines(CONSTRAINTS):
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([0-9][A-Za-z0-9_.+!-]*)", line.strip())
        assert match, f"not an exact pin: {line!r}"
        pins[match.group(1).lower().replace("_", "-")] = match.group(2)
    for name in requirement_names(RUNTIME):
        assert name in pins, f"{name} is not pinned in constraints.txt"
    for name in ("werkzeug", "jinja2", "markupsafe", "itsdangerous", "click", "blinker", "packaging"):
        assert name in pins
    for dev_only in ("pytest", "matplotlib", "scikit-learn", "statsmodels", "ipykernel"):
        assert dev_only not in pins
    assert pins["gunicorn"] == re.search(r"gunicorn==(\S+)", RUNTIME).group(1)


def test_package_data_lists_the_non_python_files_the_installed_package_reads():
    """A non-editable install only has the files pyproject.toml lists; db.load reads schema.sql next to itself."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"shubha.db" = ["schema.sql"]' in pyproject
    assert (ROOT / "src" / "shubha" / "db" / "schema.sql").is_file()
    assert ('"shubha.console" = ["templates/*.html", "static/*.css", "static/*.js", "static/fonts/*", '
            '"data/*.json"]') in pyproject


# ---------------------------------------------------------------- docker-compose.yml

def test_compose_has_the_four_services_and_one_named_volume():
    for service in ("build-db", "api", "scorer", "console"):
        assert re.search(rf"^  {service}:\s*$", COMPOSE, re.M), service
    assert re.search(r"^volumes:\n  db:", COMPOSE, re.M)
    assert "db:/data" in COMPOSE
    assert not re.search(r"^\s*- (\.{1,2}/|/[^:\s]*:)", COMPOSE, re.M), "no bind mount in the main compose file"


def test_published_ports_are_bound_to_loopback_only():
    ports = re.findall(r'^\s*- "([^"]*:\d+)"\s*$', COMPOSE, re.M)
    assert len(ports) == 2
    for port in ports:
        assert port.startswith("127.0.0.1:"), port
    assert any(p.endswith(":5000") for p in ports) and any(p.endswith(":5001") for p in ports)


@pytest.mark.parametrize("name", SECRET_NAMES)
def test_secrets_are_required_variables_and_never_literals(name):
    assignments = [line for line in code_lines(COMPOSE) if re.match(rf"\s*{name}:", line)]
    assert assignments, f"{name} is not passed to any service"
    for line in assignments:
        assert re.search(r":\s*\$\{" + name + r":\?[^}]+\}\s*$", line), line


def test_no_secret_looking_literal_in_any_docker_file():
    for text in (DOCKERFILE, COMPOSE, REAL_DATA):
        for line in code_lines(text):
            assert not re.search(r"(?i)(password|secret|api_key|token)\w*\s*[:=]\s*[\"']?(?!\$\{)[A-Za-z0-9_-]{8,}",
                                 line), line


def test_compose_starts_things_in_the_right_order_and_uses_existing_modules():
    assert re.search(r"api:\n\s+condition: service_healthy", COMPOSE)
    assert "condition: service_completed_successfully" in COMPOSE
    for fragment in ('"shubha.db.load"', "shubha.replay_score", "--allow-remote", "http://api:5000", "nb-v3",
                     "shubha.console.wsgi:app", "SHUBHA_CONSOLE_ALLOW_REMOTE_API", "SHUBHA_CONSOLE_INSECURE_COOKIE",
                     "SHUBHA_DEMO", "SHUBHA_RUNS_LOG: /app/experiments/runs.jsonl"):
        assert fragment in COMPOSE, fragment
    assert "entrypoint" not in COMPOSE.lower(), "no entrypoint script: services use `command:` of existing modules"


def test_insecure_cookie_is_documented_as_local_only():
    line = next(line for line in COMPOSE.splitlines() if "SHUBHA_CONSOLE_INSECURE_COOKIE:" in line)
    assert "LOCAL ONLY" in line


def test_every_long_running_service_has_a_healthcheck_and_one_shots_have_none():
    assert COMPOSE.count("healthcheck:") == 4
    assert COMPOSE.count("disable: true") == 2  # build-db and scorer
    assert "/health" in COMPOSE and "/login" in COMPOSE


def test_services_are_locked_down():
    for fragment in ("read_only: true", "cap_drop:", "no-new-privileges:true"):
        assert fragment in COMPOSE


def test_build_db_is_not_part_of_a_plain_up():
    block = COMPOSE.split("  build-db:")[1].split("  api:")[0]
    assert 'profiles: ["setup"]' in block


def test_the_console_and_scorer_mount_the_database_read_only():
    assert COMPOSE.count("- db:/data:ro") == 2
    assert COMPOSE.count("- db:/data\n") == 2  # build-db and api write


def test_real_data_override_mounts_a_read_only_bind_and_turns_the_demo_banner_off():
    assert "read_only: true" in REAL_DATA and "target: /input" in REAL_DATA and "type: bind" in REAL_DATA
    assert "create_host_path: false" in REAL_DATA
    assert 'SHUBHA_DEMO: "0"' in REAL_DATA
    assert "./data/processed" in REAL_DATA
    assert not re.search(r"(?i)(password|secret|api_key)", REAL_DATA)


# ---------------------------------------------------------------- .env.example and .gitignore

def test_env_example_has_three_placeholders_that_are_too_short_to_be_used():
    values = {}
    for line in code_lines(ENV_EXAMPLE):
        name, _, value = line.partition("=")
        values[name] = value
    for name in SECRET_NAMES:
        assert values[name] == "REPLACE_ME", name
        assert len(values[name]) < min(MINIMUM_LENGTH.values())  # the API and console refuse to start on it
    text = ENV_EXAMPLE
    for number in ("16", "32", "12"):
        assert number in text
    assert "DIFFERENT" in text and "LOCAL ONLY" in text


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_env_is_ignored_by_git_and_env_example_is_not():
    ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT).returncode
    assert ignored == 0
    assert subprocess.run(["git", "check-ignore", "-q", ".env.example"], cwd=ROOT).returncode == 1


# ---------------------------------------------------------------- .dockerignore

def dockerignore_rules(text):
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


def to_regex(pattern):
    """Translate one .dockerignore pattern (Go filepath.Match plus **) into a regex for a relative path."""
    pattern = pattern.strip("/")
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out)


def is_ignored(path, rules):
    """True if the path (or one of its parent folders) is excluded; the last matching rule wins."""
    parts = path.split("/")
    ignored = False
    for rule in rules:
        negate = rule.startswith("!")
        regex = to_regex(rule[1:] if negate else rule)
        if any(regex.fullmatch("/".join(parts[:n])) for n in range(1, len(parts) + 1)):
            ignored = not negate
    return ignored


MUST_BE_EXCLUDED = [
    ".git/config", ".venv/bin/python", ".claude/settings.json", ".claude/worktrees/x/a.py", ".env", ".env.local",
    "data/processed/train_sample.csv", "data/raw/PS_log.csv", "data/console.db", "notebooks/03_model_results.ipynb",
    "tests/test_docker_files.py", "build/lib/shubha/x.py", "src/shubha/__pycache__/x.cpython-312.pyc",
    "src/shubha/web/__pycache__/app.pyc", "x/y/z.csv", "top.csv", "x/y/store.db", "store.db", "store.db-journal",
    "docs/M1_Proposal.pdf", "docs/design.md", "bundles/a.zip", "src/shubha/bundles/x", "data/shubha.db",
    "experiments/feature_search/cache.pkl", "models/m.pkl", ".github/workflows/python-app.yml",
]
MUST_BE_SENT = [
    "src/shubha/__init__.py", "src/shubha/db/schema.sql", "src/shubha/console/templates/base.html",
    "src/shubha/console/static/console.css", "models/nb_v3.json", "experiments/runs.jsonl", "pyproject.toml",
    "requirements-runtime.txt", "constraints.txt", "Dockerfile", ".env.example",
]


@pytest.mark.parametrize("path", MUST_BE_EXCLUDED)
def test_dockerignore_excludes(path):
    assert is_ignored(path, dockerignore_rules(DOCKERIGNORE)), path


@pytest.mark.parametrize("path", MUST_BE_SENT)
def test_dockerignore_keeps_what_the_image_needs(path):
    assert not is_ignored(path, dockerignore_rules(DOCKERIGNORE)), path


def test_dockerignore_has_the_required_entries():
    rules = set(dockerignore_rules(DOCKERIGNORE))
    for entry in (".git", ".venv", ".claude", "data/", "**/*.db", "**/*.csv", "notebooks/", "tests/", "build/",
                  "**/__pycache__", "bundles/", "docs/*.pdf"):
        assert entry in rules, entry


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_no_tracked_file_the_image_copies_is_excluded_by_mistake():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    rules = dockerignore_rules(DOCKERIGNORE)
    for needed in ("models/nb_v3.json", "experiments/runs.jsonl", "requirements-runtime.txt", "constraints.txt",
                   "pyproject.toml"):
        if needed in tracked:
            assert not is_ignored(needed, rules)
    sources = [p for p in tracked if p.startswith("src/")]
    assert sources and not [p for p in sources if is_ignored(p, rules)]


# ---------------------------------------------------------------- docker compose config (skipped without docker)

GOOD_ENV = {"SHUBHA_API_KEY": "a" * 20, "SHUBHA_CONSOLE_SECRET": "b" * 40, "SHUBHA_CONSOLE_PASSWORD": "c" * 16}


def compose_config(env, *files):
    command = ["docker", "compose"]
    for name in files or ("docker-compose.yml",):
        command += ["-f", name]
    # an empty --env-file: a .env file in the project folder (a developer's real secrets) must not leak into a test
    command += ["--env-file", os.devnull, "--project-directory", str(ROOT), "--profile", "setup", "config",
                "--format", "json"]
    full_env = {k: v for k, v in os.environ.items() if not k.startswith("SHUBHA_")}
    full_env.update(env)
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=full_env)


@pytest.mark.skipif(not HAS_COMPOSE, reason="docker compose is not installed")
def test_compose_config_resolves_and_ports_are_loopback():
    result = compose_config(GOOD_ENV)
    assert result.returncode == 0, result.stderr
    config = json.loads(result.stdout)
    assert set(config["services"]) == {"build-db", "api", "scorer", "console"}
    published = [(name, p) for name, s in config["services"].items() for p in s.get("ports", [])]
    assert len(published) == 2
    for name, port in published:
        assert port["host_ip"] == "127.0.0.1", name
    assert config["volumes"]["db"] is not None
    for name, service in config["services"].items():
        for volume in service.get("volumes", []):
            assert volume["type"] == "volume", f"{name} mounts something that is not the named volume"
    console = config["services"]["console"]
    assert console["environment"]["SHUBHA_API_URL"] == "http://api:5000"
    assert console["environment"]["SHUBHA_CONSOLE_ALLOW_REMOTE_API"] == "1"
    assert console["environment"]["SHUBHA_DEMO"] == "1"
    assert console["depends_on"]["api"]["condition"] == "service_healthy"
    assert console["depends_on"]["scorer"]["condition"] == "service_completed_successfully"
    scorer = config["services"]["scorer"]
    assert scorer["depends_on"]["api"]["condition"] == "service_healthy"
    assert "--allow-remote" in scorer["command"] and "nb-v3" in scorer["command"]
    assert config["services"]["api"]["environment"]["SHUBHA_API_KEY"] == GOOD_ENV["SHUBHA_API_KEY"]


@pytest.mark.skipif(not HAS_COMPOSE, reason="docker compose is not installed")
@pytest.mark.parametrize("missing", SECRET_NAMES)
def test_compose_refuses_to_run_without_each_secret(missing):
    env = {k: v for k, v in GOOD_ENV.items() if k != missing}
    result = compose_config(env)
    assert result.returncode != 0
    assert missing in result.stderr
    assert not any(value in result.stderr for value in GOOD_ENV.values())


@pytest.mark.skipif(not HAS_COMPOSE, reason="docker compose is not installed")
def test_compose_refuses_an_empty_secret():
    result = compose_config({**GOOD_ENV, "SHUBHA_API_KEY": ""})
    assert result.returncode != 0


@pytest.mark.skipif(not HAS_COMPOSE, reason="docker compose is not installed")
def test_real_data_override_adds_one_read_only_bind_mount_to_build_db_only():
    result = compose_config(GOOD_ENV, "docker-compose.yml", "docker-compose.real-data.yml")
    assert result.returncode == 0, result.stderr
    services = json.loads(result.stdout)["services"]
    binds = [(name, v) for name, s in services.items() for v in s.get("volumes", []) if v["type"] == "bind"]
    assert [name for name, _ in binds] == ["build-db"]
    assert binds[0][1]["target"] == "/input/console_range.csv" and binds[0][1]["read_only"] is True
    assert "/input/console_range.csv" in services["build-db"]["command"]
    assert services["console"]["environment"]["SHUBHA_DEMO"] == "0"


# ---------------------------------------------------------------- CI

WORKFLOW = (ROOT / ".github" / "workflows" / "python-app.yml").read_text(encoding="utf-8")


def test_ci_has_a_docker_job_that_builds_starts_checks_and_cleans_up():
    job = WORKFLOW.split("\n  docker:")[1]
    for fragment in ("docker compose build", "docker compose run --rm build-db", "docker compose up --wait",
                     "http://127.0.0.1:5000/health", "http://127.0.0.1:5001/login", "docker compose down -v",
                     "openssl rand", "if: always()"):
        assert fragment in job, fragment
    # the secrets are made on the runner, never written into the workflow
    assert not re.search(r"SHUBHA_(API_KEY|CONSOLE_SECRET|CONSOLE_PASSWORD)=[A-Za-z0-9]{8,}", job)
    assert job.index("docker compose build") < job.index("build-db") < job.index("up --wait") < job.index("down -v")


def test_real_data_override_mounts_one_file_never_a_folder():
    """The folder data/processed also holds the held-out test set; only console_range.csv may be visible."""
    text = "\n".join(code_lines(REAL_DATA))
    assert "target: /input/console_range.csv" in text
    assert "target: /input\n" not in text + "\n"
    assert "SHUBHA_INPUT_FILE" in text and "SHUBHA_INPUT_DIR" not in text


# ---------------------------------------------------------------- the optional "live" profile (scorer-live)

def service_block(name):
    """The text of one service in docker-compose.yml (from its header to the next service or section)."""
    match = re.search(rf"^  {name}:.*?(?=^  [a-z][a-z-]*:|^volumes:)", COMPOSE, re.M | re.S)
    assert match, name
    return "\n".join(code_lines(match.group(0))) + "\n"


def compose_profiles(env, *profiles):
    command = ["docker", "compose", "--env-file", os.devnull, "--project-directory", str(ROOT)]
    for profile in profiles:
        command += ["--profile", profile]
    command += ["config", "--format", "json"]
    full_env = {k: v for k, v in os.environ.items() if not k.startswith("SHUBHA_")}
    full_env.update(env)
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=full_env)


def test_scorer_live_is_a_separate_service_in_the_live_profile_only():
    block = service_block("scorer-live")
    assert 'profiles: ["live"]' in block
    assert COMPOSE.count("profiles:") == 2                          # "setup" for build-db and "live" for scorer-live
    for other in ("build-db", "api", "scorer", "console"):
        assert "live" not in service_block(other).replace("scorer-live", ""), other


def test_scorer_live_replays_slowly_over_steps_101_to_250_through_the_same_tool():
    block = service_block("scorer-live")
    for fragment in ("shubha.replay_score", "--allow-remote", "http://api:5000", "nb-v3", "/data/shubha.db"):
        assert fragment in block, fragment
    assert re.search(r"- --steps\n\s+- 101-250\n", block) and re.search(r'- --pace\n\s+- "0\.2"\n', block)


def test_scorer_live_takes_everything_else_from_scorer_so_it_has_the_same_read_only_rules():
    assert re.search(r"^  scorer:\n    &scorer\n    <<: \*shubha\n", COMPOSE, re.M)
    block = service_block("scorer-live")
    assert "<<: *scorer" in block
    for forbidden in ("volumes:", "ports:", "environment:", "- db:/data", "healthcheck:", "restart:", "privileged",
                      "network_mode", "cap_add"):
        assert forbidden not in block, forbidden


def test_nothing_waits_for_scorer_live_and_the_default_counts_are_unchanged():
    assert "scorer-live" not in service_block("console") and "scorer-live" not in service_block("api")
    assert COMPOSE.count("healthcheck:") == 4 and COMPOSE.count("disable: true") == 2
    assert COMPOSE.count("- db:/data:ro") == 2 and len(re.findall(r'^\s*- "([^"]*:\d+)"\s*$', COMPOSE, re.M)) == 2


@pytest.mark.skipif(not HAS_COMPOSE, reason="docker compose is not installed")
def test_without_the_live_profile_the_stack_has_exactly_the_three_services_and_no_pace():
    result = compose_profiles(GOOD_ENV)
    assert result.returncode == 0, result.stderr
    assert set(json.loads(result.stdout)["services"]) == {"api", "scorer", "console"}
    assert "--pace" not in result.stdout and "101-250" not in result.stdout and "scorer-live" not in result.stdout
    setup = compose_profiles(GOOD_ENV, "setup")
    assert set(json.loads(setup.stdout)["services"]) == {"build-db", "api", "scorer", "console"}


@pytest.mark.skipif(not HAS_COMPOSE, reason="docker compose is not installed")
def test_the_live_profile_adds_one_read_only_scorer_and_changes_nothing_else():
    plain = json.loads(compose_profiles(GOOD_ENV).stdout)
    live = json.loads(compose_profiles(GOOD_ENV, "live").stdout)
    assert set(live["services"]) == {"api", "scorer", "console", "scorer-live"}
    for name in ("api", "scorer", "console"):
        assert live["services"][name] == plain["services"][name], name
    scorer, fast = live["services"]["scorer"], live["services"]["scorer-live"]
    assert fast["command"][:-4] == scorer["command"][:-2]
    assert fast["command"][-4:] == ["--steps", "101-250", "--pace", "0.2"]
    assert fast["command"][fast["command"].index("--steps") + 1] == "101-250"
    assert fast["command"][fast["command"].index("--pace") + 1] == "0.2"
    assert [v["read_only"] for v in fast["volumes"]] == [True] and fast["volumes"][0]["target"] == "/data"
    assert fast["depends_on"]["api"]["condition"] == "service_healthy"
    assert fast.get("ports") is None and fast["environment"] == scorer["environment"]
    assert fast["read_only"] is True and fast["cap_drop"] == ["ALL"] and fast["security_opt"] == scorer["security_opt"]
    assert fast["healthcheck"] == {"disable": True}


@pytest.mark.skipif(not HAS_COMPOSE, reason="docker compose is not installed")
def test_the_live_profile_still_needs_the_three_secrets():
    for missing in SECRET_NAMES:
        env = {k: v for k, v in GOOD_ENV.items() if k != missing}
        assert compose_profiles(env, "live").returncode != 0, missing
