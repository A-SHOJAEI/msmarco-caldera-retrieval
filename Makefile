PYTHON ?= python
CONFIG ?= configs/smoke.yaml

.PHONY: setup data train eval report all clean

setup:
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PYTHON) -m pip install -r requirements.txt

data:
	PYTHONPATH=src $(PYTHON) scripts/data.py --config $(CONFIG)

train:
	PYTHONPATH=src $(PYTHON) scripts/train.py --config $(CONFIG)

eval:
	PYTHONPATH=src $(PYTHON) scripts/eval.py --config $(CONFIG)

report:
	PYTHONPATH=src $(PYTHON) scripts/report.py --config $(CONFIG)

all: data train eval report

clean:
	rm -rf artifacts/*
	rm -rf data/processed/*
