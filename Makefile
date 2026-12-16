PYTHON ?= python3
PYTEST_CMD ?= $(PYTHON) -m unittest discover -s python/tests -v

.PHONY: run test test-go test-python compile-python build worker inference

run:
	go run cmd/server/main.go

test: test-go test-python

test-go:
	go test ./...

test-python:
	$(PYTEST_CMD)

compile-python:
	$(PYTHON) -m compileall -q python

build:
	go build -o bin/server cmd/server/main.go

worker:
	$(PYTHON) python/analytics/worker_main.py --help

inference:
	$(PYTHON) python/analytics/inference_service.py --host 127.0.0.1 --port 8788
