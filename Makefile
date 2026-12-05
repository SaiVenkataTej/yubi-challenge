.PHONY: run test bench local-run local-test

PYTHON ?= python3
PYTHONPATH ?= src

run:
	docker build -t bondengine . && docker run --rm bondengine

test:
	docker build -t bondengine . && docker run --rm bondengine python -m pytest -q

bench:
	docker build -t bondengine . && docker run --rm bondengine python scripts/benchmark.py --n 5000

local-run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bondengine.cli --input data/sample_bonds.csv --output out/results.csv --errors out/errors.csv && head -n 5 out/results.csv && cat out/errors.csv

local-test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q
