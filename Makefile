PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: help venv install data train all app test lint clean

help:
	@grep -E '^[a-z-]+:.*?##' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

venv: ## create the virtualenv
	python3 -m venv .venv

install: venv ## install package + dev deps
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e ".[dev]"

data: ## generate messy raw records, then clean + build features
	$(PY) -m pvp.cli generate
	$(PY) -m pvp.cli clean
	$(PY) -m pvp.cli features

train: ## train valuation + price-drop models
	$(PY) -m pvp.cli train

all: ## full pipeline end to end
	$(PY) -m pvp.cli all

app: ## launch the Streamlit dashboard
	.venv/bin/streamlit run app/streamlit_app.py

test: ## run the test suite
	$(PY) -m pytest

lint: ## lint + format check
	.venv/bin/ruff check src app tests
	.venv/bin/ruff format --check src app tests

clean: ## remove generated data and artefacts
	rm -rf data/raw/* data/interim/* data/processed/* artifacts/* reports/*
	touch data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep artifacts/.gitkeep reports/.gitkeep
