# Shubha demo image: the scoring API, the analyst console and the one-shot tools (db.load, replay_score).
# One image, started with a different command per service (see docker-compose.yml).
# Local demo only: no HTTPS, one shared password, invented DEMO data unless you mount your own CSV.
ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# a non-root user; /data holds the SQLite file (a named volume), /input is for an optional read-only CSV mount
RUN groupadd --system --gid 10001 shubha \
 && useradd --system --uid 10001 --gid shubha --no-create-home --shell /usr/sbin/nologin shubha \
 && mkdir /app /data /input /demo \
 && chown shubha:shubha /data

WORKDIR /app

# 1) the runtime packages, with exact versions (this layer is cached until these two files change)
COPY requirements-runtime.txt constraints.txt ./
RUN python -m pip install -r requirements-runtime.txt -c constraints.txt

# 2) the shubha package, a normal (not editable) install; the sources are removed afterwards so only the
#    installed copy can be imported
COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install --no-deps -c constraints.txt . \
 && rm -rf /app/src /app/build /app/pyproject.toml /app/*.egg-info

# 3) the files the app reads at run time: the model and the experiment log
COPY models/nb_v3.json ./models/nb_v3.json
COPY experiments/runs.jsonl ./experiments/runs.jsonl

# 4) the DEMO data: invented, PaySim-shaped, steps 1-250 only, the same file every build (seed 7)
RUN python -m shubha.demo_data --out /demo/demo.csv --rows 5000 --seed 7 \
 && chmod -R a-w /demo

# defaults for the services; docker-compose.yml sets the secrets (they are never in the image)
ENV SHUBHA_MODEL=/app/models/nb_v3.json \
    SHUBHA_DB=/data/shubha.db \
    SHUBHA_RUNS_LOG=/app/experiments/runs.jsonl

USER shubha
EXPOSE 5000

# the default health check is for the API; the console and the one-shot services override it in docker-compose.yml
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3).read()"]

# one worker with several threads: SQLite allows one writer at a time, so more processes would only wait
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "60", \
     "--worker-tmp-dir", "/dev/shm", "--access-logfile", "-", "shubha.web.wsgi:app"]
