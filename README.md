# svwatergo

A Go rewrite of the Salinas Valley Distributed water project with an emphasis on reliability and scalability, plus Python analytics/ML and a React dashboard.

## Monorepo layout

- `cmd/`, `internal/`, `pkg/` — Go API, ingestion, auth, audio/analytics control plane.
- `frontend/svwaternet/` — React/CoreUI dashboard.
- `python/ml/` — shared ML pipeline; clean model code in `python/ml/audio/` and `python/ml/timeseries/`, with `python/ml/train/` legacy shims.
- `python/analytics/` — analytics job worker, warm audio inference service, feature/PCA libraries, research CLIs; dataset builders live in `python/analytics/audio_datasets/`.
- `python/tests/` — Python test suite.
- `scripts/` — operational and research sweep scripts.
- `docs/` — architecture notes and the production audio inference roadmap.
- `data/` — local, git-ignored database snapshot, datasets, models, and generated artifacts.

## Python development

Use the project virtualenv on this machine:

```bash
~/.venvs/svwatergo/bin/python -m unittest discover -s python/tests -v
```

Install the Python packages (editable) and optional extras as needed:

```bash
~/.venvs/svwatergo/bin/pip install -e ".[dev]"
~/.venvs/svwatergo/bin/pip install -e ".[s3,audio,plot]"
```

The Go backend executes analytics jobs through the Python worker or the warm inference HTTP service:

```bash
# Worker entrypoint (invoked by Go Runner with a JSON job spec + result path)
~/.venvs/svwatergo/bin/python python/analytics/worker_main.py --help

# Warm inference service
~/.venvs/svwatergo/bin/python python/analytics/inference_service.py --host 127.0.0.1 --port 8788
```

## Serving boundary

The Go API is the **control plane**: authentication, request validation, job state, and API contracts.
Python is the **execution plane** for model inference and analytics jobs.

Audio models are currently `joblib` (scikit-learn PCA/SVM) or PyTorch `.pt` bundles. They are served by
`python/analytics/inference_service.py` (or the worker subprocess fallback) rather than reimplemented in Go.
See `docs/production_audio_inference_roadmap.md` for the production plan and `python/ml/README.md` /
`python/analytics/README.md` for pipeline commands.

## Critical needs

- [x] Collect data from an arbitrary number of sites and store it in a database
- [x] Serve basic HTTP endpoints for querying point and range data for frontend dashboards
- [ ] Monitor incoming data and report abnormalities
  - [ ] Rule-based validation for each system with explicit acceptable ranges
- [ ] Tight coupling between frontend and backend datatypes (JSON schema, human-readable names, ranges, chart types)
- [ ] API endpoint that gives dashboard-ready data including soft sensors
- [ ] Behavior verified and testable
- [ ] MQTT support
