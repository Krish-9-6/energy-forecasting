PYTHON ?= python

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python
else
VENV_PY := .venv/bin/python
endif

.PHONY: setup test lint backtest

setup:
	$(PYTHON) -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -e ".[dev]"

test:
	$(VENV_PY) -m pytest

lint:
	$(VENV_PY) -m ruff check .

backtest:
	$(VENV_PY) -m src.eval.backtest
