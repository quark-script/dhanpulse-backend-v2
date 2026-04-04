.PHONY: dev test lint migrate format install

install:
	uv sync

install-all:
	uv sync --all-extras

dev:
	uv run uvicorn app.main:app --reload --port 8000

test:
	uv run pytest tests/ -v --cov=app --cov-report=term-missing

lint:
	uv run ruff check app/ tests/
	uv run mypy app/

format:
	uv run ruff format app/ tests/
	uv run ruff check --fix app/ tests/

migrate:
	uv run alembic upgrade head

migrate-new:
	uv run alembic revision --autogenerate -m "$(MSG)"
