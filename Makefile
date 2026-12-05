.PHONY: run test

PYTHON ?= python
PYTHONPATH ?= src

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bondengine.cli --input data/sample_bonds.csv

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -v
