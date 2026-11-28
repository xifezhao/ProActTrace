PYTHON ?= python3
PYTHONPATH := src:.

.PHONY: test kick-the-tires reproduce clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

kick-the-tires:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/reproduce_all.py --mode kick-the-tires

reproduce:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/reproduce_all.py --mode full

clean:
	rm -rf results/ build/ dist/ *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
