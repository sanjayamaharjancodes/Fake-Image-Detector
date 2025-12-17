.PHONY: install test build up down clean

install:
	poetry install

test:
	poetry run pytest tests/ -v

build:
	docker-compose build

up:
	docker-compose up -d

down:
	docker-compose down

clean:
	docker-compose down -v
	rm -rf volumes/*

lint:
	poetry run ruff check backend/
	poetry run mypy backend/

format:
	poetry run black backend/ tests/

