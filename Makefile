# Variables
APP_NAME=feed-ml-service
PYTHON=poetry run python
ALEMBIC=poetry run alembic
DOCKER_IMAGE=cr.xsenth.com/neosenth/vihi-feed-ml

.PHONY: all run test clean help \
        migrate-up migrate-down migrate-status migrate-create migrate-force

all: help

run: ## Run the service locally
	@echo "Starting $(APP_NAME)..."
	poetry run python -m app.main

activate: ## Instructions to activate the poetry environment
	@echo "To activate the environment, run:"
	@echo "source $$(poetry env info --path)/bin/activate"

deactivate: ## Instructions to deactivate the environment
	@echo "To deactivate the environment, simply run:"
	@echo "deactivate"

test: ## Run tests
	poetry run pytest

clean: ## Remove temporary files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# ==================== Migration Commands ====================

migrate-up: ## Apply all pending migrations
	@echo "Applying migrations..."
	$(ALEMBIC) upgrade head
	@echo "Migrations applied successfully."

migrate-down: ## Rollback the last migration
	@echo "Rolling back last migration..."
	$(ALEMBIC) downgrade -1
	@echo "Migration rolled back successfully."

migrate-status: ## Show current migration version
	@$(ALEMBIC) current

migrate-create: ## Create a new migration (usage: make migrate-create NAME=add_table)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME is required. Usage: make migrate-create NAME=add_table"; \
		exit 1; \
	fi
	$(ALEMBIC) revision --autogenerate -m "$(NAME)"

migrate-history: ## Show migration history
	$(ALEMBIC) history

# ==================== Docker Commands ====================

docker-build: ## Build docker image
	docker build -t $(DOCKER_IMAGE):latest .

# ==================== Help ====================

help: ## Show this help message
	@echo "Usage: make [target]"
	@echo ""
	@echo "Commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
