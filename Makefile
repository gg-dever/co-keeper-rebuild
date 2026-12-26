PY ?= .venv/bin/python

.PHONY: setup data semantic eval study train test lint serve demo web-model site

setup:
	python3.12 -m venv .venv
	$(PY) -m pip install -r requirements.lock
	$(PY) -m pip install --no-deps -e .

data:
	$(PY) -m cokeeper.synth

# the study picks the model, so it runs too; it needs `make semantic` once
eval: data
	$(PY) -m cokeeper.evaluate --readme README.md
	$(PY) -m cokeeper.study --audit AUDIT.md --readme README.md

# downloads the pinned 90 MB sentence-embedding model once; only the study needs it
semantic:
	$(PY) -m cokeeper.semantic

study: data
	$(PY) -m cokeeper.study --audit AUDIT.md --readme README.md

train:
	$(PY) -m cokeeper.train

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

serve:
	$(PY) -m uvicorn cokeeper.api:app --port 8000

demo:
	$(PY) -m streamlit run app/demo.py

# the final model and examples for the explainer site; commit what it writes
web-model:
	$(PY) -m cokeeper.export_web

site: web-model
	cd site && npm ci && npm test && npm run build
