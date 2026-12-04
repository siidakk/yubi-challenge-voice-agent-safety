IMAGE ?= yubi-voice-audit
PY ?= python

.PHONY: run test demo bench local clean

# one command: build the image, run tests + demo, reports land in ./out
run:
	mkdir -p out && chmod a+w out && docker build -t $(IMAGE) . && docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

test:
	$(PY) -m pytest

demo:
	PYTHONPATH=src $(PY) -m callaudit demo --out out

bench:
	PYTHONPATH=src $(PY) -m callaudit bench --calls 100000 --repeats 5 --out out/bench

local:
	$(PY) -m pip install -r requirements-dev.txt && $(MAKE) test demo

clean:
	rm -rf out .pytest_cache .hypothesis
