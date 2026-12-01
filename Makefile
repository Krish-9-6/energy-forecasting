PYTHON ?= python

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python
else
VENV_PY := .venv/bin/python
endif

.PHONY: setup test lint backtest data eda

setup:
	$(PYTHON) -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -e ".[dev]"
	$(VENV_PY) -m ipykernel install --sys-prefix --name energy-forecasting

test:
	$(VENV_PY) -m pytest

lint:
	$(VENV_PY) -m ruff check .

backtest:
	$(VENV_PY) -m src.eval.backtest
	$(VENV_PY) -m src.models.lgbm
	$(VENV_PY) -m src.models.deep
	$(VENV_PY) -m src.eval.compare
	$(VENV_PY) -m src.optimize.reserve

data:
	$(VENV_PY) -m src.data.weather
	$(VENV_PY) -m src.data.load

eda:
	$(VENV_PY) -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
