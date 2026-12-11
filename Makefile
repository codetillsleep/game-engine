.PHONY: up down logs ps lint format typecheck test

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f

ps:
	docker compose ps

lint:
	ruff check .
	npm --prefix apps/web run lint

format:
	ruff format .

typecheck:
	mypy packages/meshcore/src packages/rigcore/src packages/providers/src apps/api/src
	npm --prefix apps/web run typecheck

test:
	pytest
	npm --prefix apps/web run test
