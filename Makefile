PYTHON ?= python3

.PHONY: install test smoke train-toy eval-toy

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

smoke:
	PYTHONPATH=src $(PYTHON) scripts/normalize_dataset.py data=toy
	PYTHONPATH=src $(PYTHON) scripts/build_mixture.py data=toy
	PYTHONPATH=src $(PYTHON) scripts/train.py data=toy model=t5_small task=selective_any_to_any training=toy
	PYTHONPATH=src $(PYTHON) scripts/evaluate.py data=toy checkpoint=outputs/train/toy/latest.pt
	PYTHONPATH=src $(PYTHON) scripts/export_predictions.py data=toy checkpoint=outputs/train/toy/latest.pt
	PYTHONPATH=src $(PYTHON) scripts/build_retrieval_index.py data=toy

train-toy:
	PYTHONPATH=src $(PYTHON) scripts/train.py data=toy model=t5_small task=selective_any_to_any training=toy

eval-toy:
	PYTHONPATH=src $(PYTHON) scripts/evaluate.py data=toy checkpoint=outputs/train/toy/latest.pt
