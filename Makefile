CONFIG ?= configs/default.yaml

.PHONY: help setup train experiments app test lint

help:
	@echo "make setup        - install the package and dependencies (run inside the conda env)"
	@echo "make train        - train ResNet-18, pick threshold on val, save model + reference stats"
	@echo "make experiments  - run the full scenario x severity x onset x seed grid, write results"
	@echo "make app          - launch the Streamlit dashboard"
	@echo "make test         - run the test suite"
	@echo "make lint         - run ruff"

setup:
	pip install -e ".[dev]"

train:
	python -m drift_monitor.model --config $(CONFIG)

experiments:
	python -m drift_monitor.evaluate --config $(CONFIG)

app:
	streamlit run app/streamlit_app.py

test:
	pytest -q

lint:
	ruff check src tests app streamlit_app.py
