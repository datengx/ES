PY ?= python3

.PHONY: help test runtime clean macs lint

help:
	@echo "make test      - run the full test suite (builds the C runtime)"
	@echo "make runtime   - build the reference C runtime"
	@echo "make macs      - print cost / receptive field for every preset"
	@echo "make clean     - remove build artefacts"

test: runtime
	$(PY) -m pytest tests/ -q

runtime:
	$(MAKE) -C runtime

macs:
	$(PY) -m pdp.model.macs

clean:
	$(MAKE) -C runtime clean
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
