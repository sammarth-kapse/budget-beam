.DEFAULT_GOAL := build
export PYTHONPATH := python

.PHONY: build test test-app smoke figs check-venv clean

check-venv:
	@test -x .venv/bin/python && test -f .venv/pyvenv.cfg || { echo "Budget Beam requires .venv/bin/python. See README.md." >&2; exit 1; }

build: check-venv
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j

test: check-venv
	./.venv/bin/python -m pytest tests -q

test-app: check-venv
	./.venv/bin/python -m pytest demo/tests app/tests -q

figs: check-venv
	PYTHONHASHSEED=0 PYTHONPATH=python ./.venv/bin/python -m scripts.figs.all

smoke: check-venv
	BUDGET_BEAM_DATA=$${BUDGET_BEAM_DATA:-/tmp/bb-data} ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps offline timed loaded

clean:
	rm -rf build python/budget_beam/_core*.so
