IMAGE ?= yubi-bond-engine
# DATA=/path/to/folder prices that folder (mounted read-only) instead of the sample book in the image.
DATA ?=

.PHONY: run build test bench stress serve local

run: build                ## build the image (runs the test suite), price the book (DATA, default the sample), results in ./out
	mkdir -p out
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/out:/app/out" \
		$(if $(DATA),-v "$(abspath $(DATA)):/data:ro") $(IMAGE) \
		$(if $(DATA),python -m bondengine run --data /data --out /app/out --bench-n 10000)

build:
	docker build -t $(IMAGE) .

test: build               ## run the test suite inside the container
	docker run --rm $(IMAGE) python -m pytest

stress: build             ## 3,000 random bonds per property instead of 60
	docker run --rm -e HYPOTHESIS_PROFILE=stress $(IMAGE) python -m pytest tests/test_invariants.py

bench: build              ## 100k-bond throughput benchmark
	docker run --rm $(IMAGE) python -m bondengine bench --n 100000

serve: build              ## JSON pricing API on localhost:8080 (holiday files from DATA, default the sample)
	docker run --rm -p 8080:8080 $(if $(DATA),-v "$(abspath $(DATA)):/data:ro") $(IMAGE) \
		python -m bondengine serve --host 0.0.0.0 --port 8080 $(if $(DATA),--data /data)

local:                    ## no Docker: venv + pinned deps + tests + run
	python3 -m venv .venv && .venv/bin/pip install --no-deps --require-hashes -r requirements.txt && \
	PYTHONPATH=src .venv/bin/python -m pytest && PYTHONPATH=src .venv/bin/python -m bondengine run
