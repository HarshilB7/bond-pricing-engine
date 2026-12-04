.PHONY: run test bench api docker-build docker-run

PYTHON ?= python

run:
	$(PYTHON) -m src.cli run

test:
	$(PYTHON) -m unittest discover -s tests -v

bench:
	$(PYTHON) -m src.cli bench --count 50000

api:
	$(PYTHON) -m uvicorn src.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-bond-engine .

docker-run:
	docker run --rm yubi-bond-engine
