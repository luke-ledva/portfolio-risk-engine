# Reproduce everything from the raw French files in data/raw/ (see README). Python 3.12 in .venv312.
PY := .venv312/bin/python

.PHONY: install verify test run figures report all clean

install:
	uv venv -q --python $$HOME/.local/bin/python3.12 .venv312
	uv pip install -q --python $(PY) -r requirements-lock.txt
	uv pip install -q --python $(PY) -e ".[dev]" --no-deps

verify:
	$(PY) scripts/verify_data.py

test:
	$(PY) -m pytest -q

run:
	$(PY) scripts/run_all.py

figures:
	$(PY) scripts/make_figures.py

report:
	$(PY) scripts/write_tables.py

all: verify test run figures report

clean:
	rm -rf results/*.csv results/*.json data/derived reports/figures reports/TABLES.md
