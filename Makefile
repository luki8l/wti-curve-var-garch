.PHONY: all data analysis assets pdf test lint clean

PYTHON ?= python3

all: analysis assets pdf

data:
	$(PYTHON) scripts/download_data.py

analysis:
	$(PYTHON) -m wti.analysis

assets:
	$(PYTHON) -m wti.report

pdf:
	cd reports && SOURCE_DATE_EPOCH=$${SOURCE_DATE_EPOCH:-0} FORCE_SOURCE_DATE=1 latexmk -pdf -interaction=nonstopmode report.tex factsheet.tex

test:
	pytest

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

clean:
	cd reports && latexmk -c report.tex factsheet.tex
	rm -rf output .pytest_cache .ruff_cache
