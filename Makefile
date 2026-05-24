APP_NAME=vihi-feed-ml
PYTHON=poetry run python
PYTEST=poetry run python -m pytest
ALEMBIC=poetry run python -m alembic
DOCKER_IMAGE=cr.xsenth.com/neosenth/vihi-feed-ml
DATABASE_URL?=postgresql://vihi:vihi123@localhost:5432/vihi_feed_db?sslmode=disable
SDK_REPO=https://git.xsenth.com/neosenth/vihi-gen-python.git

.PHONY: all run update-sdk update-and-run deps test test-cover clean help lint fmt \
        migrate-up migrate-down migrate-status migrate-create migrate-history \
        docker-build tag tag-patch tag-minor tag-major

all: help

run: ## Run the service locally
	@echo "Starting $(APP_NAME)..."
	$(PYTHON) -m app.main serve

update-sdk: ## Update the VIHI Gen-Python SDK (vihi-api) to the latest version
	@echo "Fetching latest vihi-gen-python tag..."
	@LATEST=$$(git ls-remote --tags "$(SDK_REPO)" 2>/dev/null | sed 's|.*refs/tags/||' | grep -v '\^{}' | sort -V | tail -1); \
	if [ -z "$$LATEST" ]; then echo "Error: Could not fetch latest tag from $(SDK_REPO)"; exit 1; fi; \
	echo "Latest tag: $$LATEST"; \
	sed -i.bak "s|@v[0-9][0-9.]*|@$$LATEST|" pyproject.toml && rm -f pyproject.toml.bak; \
	echo "Updating vihi-api SDK..."; \
	poetry lock; \
	poetry install; \
	echo "SDK updated successfully."

update-and-run: update-sdk run ## Update the SDK and then run the service

deps: ## Install dependencies
	@echo "Installing dependencies..."
	poetry install

test: ## Run tests
	$(PYTEST)

test-cover: ## Run tests with coverage
	$(PYTEST) --cov=app --cov=scripts --cov-report=term-missing

lint: ## Run basic syntax lint checks
	$(PYTHON) -m compileall app scripts

fmt: ## Placeholder for formatting checks
	@echo "No formatter configured yet (kept for parity)."

clean: ## Remove temporary files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage*

migrate-up: ## Apply all pending migrations
	@echo "Applying migrations..."
	DATABASE_URL="$(DATABASE_URL)" $(PYTHON) -m scripts.migrate up
	@echo "Migrations applied successfully."

migrate-down: ## Rollback the last migration
	@echo "Rolling back last migration..."
	DATABASE_URL="$(DATABASE_URL)" $(PYTHON) -m scripts.migrate down
	@echo "Migration rolled back successfully."

migrate-status: ## Show current migration version
	DATABASE_URL="$(DATABASE_URL)" $(PYTHON) -m scripts.migrate status

migrate-create: ## Create a new migration (usage: make migrate-create NAME=add_table)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME is required. Usage: make migrate-create NAME=add_table"; \
		exit 1; \
	fi
	DB_URL_OVERRIDE="$(DATABASE_URL)" $(ALEMBIC) revision --autogenerate -m "$(NAME)"

migrate-history: ## Show migration history
	DATABASE_URL="$(DATABASE_URL)" $(PYTHON) -m scripts.migrate history

docker-build: ## Build docker image
	docker build -t $(DOCKER_IMAGE):latest .

help: ## Show this help message
	@echo "Usage: make [target]"
	@echo ""
	@echo "Build & Run:"
	@grep -E '^(run|update-sdk|update-and-run|deps|test|test-cover|lint|fmt|clean):.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'
	@echo ""
	@echo "Migrations:"
	@grep -E '^migrate-[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'
	@echo ""
	@echo "Docker:"
	@grep -E '^docker-[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'
	@echo ""
	@echo "Versioning:"
	@grep -E '^tag(-[a-z]+)?:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

tag: tag-patch ## Tag and push a new version (defaults to patch)

tag-patch: ## Increment patch version (v1.0.0 -> v1.0.1)
	@LATEST=$$(git describe --tags --abbrev=0 2>/dev/null); \
	if [ -n "$$LATEST" ]; then \
		COMMITS=$$(git rev-list $$LATEST..HEAD --count 2>/dev/null || echo "0"); \
		if [ "$$COMMITS" -eq 0 ]; then \
			echo "No new commits since $$LATEST; skipping tag."; \
			exit 0; \
		fi; \
	fi; \
	LATEST=$${LATEST:-v0.0.0}; \
	MAJOR=$$(echo $$LATEST | sed 's/v//' | cut -d. -f1); \
	MINOR=$$(echo $$LATEST | sed 's/v//' | cut -d. -f2); \
	PATCH=$$(echo $$LATEST | sed 's/v//' | cut -d. -f3); \
	NEW_PATCH=$$((PATCH + 1)); \
	NEW_TAG="v$$MAJOR.$$MINOR.$$NEW_PATCH"; \
	echo "Bumping $$LATEST -> $$NEW_TAG"; \
	git tag -a $$NEW_TAG HEAD -m "Release $$NEW_TAG"; \
	git push origin $$NEW_TAG

tag-minor: ## Increment minor version (v1.0.3 -> v1.1.0)
	@LATEST=$$(git describe --tags --abbrev=0 2>/dev/null); \
	if [ -n "$$LATEST" ]; then \
		COMMITS=$$(git rev-list $$LATEST..HEAD --count 2>/dev/null || echo "0"); \
		if [ "$$COMMITS" -eq 0 ]; then \
			echo "No new commits since $$LATEST; skipping tag."; \
			exit 0; \
		fi; \
	fi; \
	LATEST=$${LATEST:-v0.0.0}; \
	MAJOR=$$(echo $$LATEST | sed 's/v//' | cut -d. -f1); \
	MINOR=$$(echo $$LATEST | sed 's/v//' | cut -d. -f2); \
	NEW_MINOR=$$((MINOR + 1)); \
	NEW_TAG="v$$MAJOR.$$NEW_MINOR.0"; \
	echo "Bumping $$LATEST -> $$NEW_TAG"; \
	git tag -a $$NEW_TAG HEAD -m "Release $$NEW_TAG"; \
	git push origin $$NEW_TAG

tag-major: ## Increment major version (v1.2.3 -> v2.0.0)
	@LATEST=$$(git describe --tags --abbrev=0 2>/dev/null); \
	if [ -n "$$LATEST" ]; then \
		COMMITS=$$(git rev-list $$LATEST..HEAD --count 2>/dev/null || echo "0"); \
		if [ "$$COMMITS" -eq 0 ]; then \
			echo "No new commits since $$LATEST; skipping tag."; \
			exit 0; \
		fi; \
	fi; \
	LATEST=$${LATEST:-v0.0.0}; \
	MAJOR=$$(echo $$LATEST | sed 's/v//' | cut -d. -f1); \
	NEW_MAJOR=$$((MAJOR + 1)); \
	NEW_TAG="v$$NEW_MAJOR.0.0"; \
	echo "Bumping $$LATEST -> $$NEW_TAG"; \
	git tag -a $$NEW_TAG HEAD -m "Release $$NEW_TAG"; \
	git push origin $$NEW_TAG
