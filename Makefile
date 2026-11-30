PYTHON ?= python3
VENV   ?= .venv

.PHONY: help setup test baselines

help:
	@echo "make setup      create .venv and install the pinned requirements"
	@echo "make test       run the unit tests (no network)"
	@echo "make baselines  download the data and run the study (about 15 min on a laptop CPU)"

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install -U pip
	$(VENV)/bin/pip install -r requirements-dev.txt

test:
	$(VENV)/bin/python -m pytest -q

baselines:
	$(VENV)/bin/python -m sentiment.run
