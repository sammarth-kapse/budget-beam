PYTHON ?= python3
export PYTHONPATH := python

.PHONY: build test smoke clean

build:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j

test:
	$(PYTHON) -m pytest tests -q

smoke:
	BUDGET_BEAM_DATA=$${BUDGET_BEAM_DATA:-/tmp/bb-data} $(PYTHON) -m budget_beam.cli configs/smoke.yaml --steps offline timed loaded

clean:
	rm -rf build python/budget_beam/_core*.so
