.PHONY: run-oss run-frontier eval charts install docker-build docker-run

run-oss:
	python assistants/oss/main.py

run-frontier:
	python assistants/frontier/main.py

eval:
	cd eval && python run_eval.py

charts:
	cd eval && python generate_charts.py

install:
	pip install -r requirements.txt

docker-build:
	docker build -f deploy/docker/Dockerfile -t chatx-oss .

docker-run:
	docker run -it chatx-oss
