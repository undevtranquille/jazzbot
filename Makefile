# Single entry point: one line per component per target.

.DEFAULT_GOAL := help

# One commit SHA for every target: the API reads GIT_SHA (make run, the image build arg
# via compose), the frontend build reads VITE_GIT_SHA. 12 characters, as in CI.
export GIT_SHA ?= $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
export VITE_GIT_SHA = $(GIT_SHA)

.PHONY: help install run run-web migrate fmt lint test test-integration check build up down smoke eval load load-dry ingest ingest-dry release-dry release tag

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-17s %s\n", $$1, $$2}'

install: ## Install locked dependencies and enable the git hooks
	cd backend && uv sync --locked
	cd backend/harmony && npm ci
	cd frontend && npm ci
	git config core.hooksPath .githooks

# The dev container holds no LLM key: only the mock profile can start here.
run: ## Start the API with auto-reload on http://localhost:8000 (mock LLM)
	cd backend && JAZZBOT_LLM_PROFILE=test uv run uvicorn jazzbot.main:app --reload

run-web: ## Start the frontend dev server on http://localhost:5173
	cd frontend && npm run dev

# An explicit step: the API never migrates at startup, and the image build never does.
migrate: ## Upgrade the database schema to the latest revision
	cd backend && uv run alembic upgrade head

# backend/harmony's script, checked by the frontend's ESLint and Prettier with its config:
# run from the root, as ESLint ignores files outside its working directory.
HARMONY_JS = backend/harmony/analyze.mjs
HARMONY_ESLINT = frontend/node_modules/.bin/eslint -c frontend/eslint.config.js
HARMONY_PRETTIER = frontend/node_modules/.bin/prettier --config frontend/.prettierrc.json

fmt: ## Auto-fix lint issues and format the code
	cd backend && uv run ruff check --fix && uv run ruff format
	$(HARMONY_ESLINT) --fix $(HARMONY_JS) && $(HARMONY_PRETTIER) --write $(HARMONY_JS)
	cd frontend && npm run format

# Key scan (PEM private keys, Groq keys): `!` turns a git grep match into a failure.
# Neither regex matches its own text, so this file never flags itself.
lint: ## Check lint, formatting, and that no private key is tracked
	! git grep -nIE -e 'BEGIN [A-Z ]*PRIVATE KEY' -e 'gsk_[A-Za-z0-9]{20,}'
	cd backend && uv run ruff check && uv run ruff format --check
	$(HARMONY_ESLINT) $(HARMONY_JS) && $(HARMONY_PRETTIER) --check $(HARMONY_JS)
	cd frontend && npm run lint

test: ## Run tests with coverage (no database needed)
	cd backend && uv run coverage run -m pytest -m "not integration" && uv run coverage report
	cd frontend && npm test

# No coverage: CI already reports it for the unit suite.
test-integration: ## Run integration tests against PostgreSQL (dev container db or CI)
	cd backend && uv run pytest -m integration

check: lint test ## Run lint, test and type checks: mypy, vue-tsc (as CI)
	cd backend && uv run mypy src
	cd frontend && npm run typecheck

build: ## Build the frontend bundle into frontend/dist
	cd frontend && npm run build

# Check the secret files first: compose would mount a missing one as an empty
# root-owned directory. Then one step per service, so each failure is clear: the
# database (healthy), Phoenix (not waited for: the API does not need it), the
# migration (one-shot, output shown here), the API (healthy).
# Explicit steps rather than one `up --wait`: Compose versions differ on whether an
# exited one-shot service counts as a --wait failure. --no-deps: migrate already ran.
up: ## Build, migrate and start the local stack (host only), wait until healthy
	@for f in db_password llm_api_key; do test -f "$$JAZZBOT_SECRETS_DIR/$$f" || { echo "missing $$JAZZBOT_SECRETS_DIR/$$f: set JAZZBOT_SECRETS_DIR to a directory holding the files db_password and llm_api_key" >&2; exit 1; }; done
	docker compose build api
	docker compose up --detach --wait db
	docker compose --profile dev up --detach phoenix
	docker compose run --rm migrate || { echo "make up: the migration failed (see the output above); the API was not started" >&2; exit 1; }
	docker compose up --detach --wait --no-deps api

# No --volumes: deleting the database data stays an explicit, manual choice.
# --profile dev: without it, compose would leave phoenix running.
down: ## Stop the local stack (keeps the database and traces volumes)
	docker compose --profile dev down

# Host only: runs the script in the dev container; needs make up and make run-web.
eval: ## Send a CSV's questions (DATASET, default .data/eval/questions.csv) to the real LLM via make run-web (host; asks y/N)
	docker exec -it -u vscode -w /workspaces/jazzbot jazzbot-dev /usr/local/bin/python3 scripts/eval.py $(if $(DATASET),"$(DATASET)")

smoke: ## Check /ready and the jazz_sheet table, then two /v1/chat turns against the real LLM (running stack)
	sh scripts/smoke.sh

# Charts: one directory per source (source.toml and *.jazz files).
DATA ?= .data

# Host only, after `make up`: the migrate service's image and secret (db_password only),
# DATA mounted read-only. Refused files are logged; only a setup or database error fails.
# test -d first: Docker would create a missing bind path as an empty directory, and the
# load would then succeed with nothing in it.
load: ## Load the charts from DATA (default .data) into the database (host, after make up)
	@test -d "$(DATA)" || { echo "make load: $(DATA) is not a directory" >&2; exit 1; }
	docker compose build api
	docker compose run --rm -v "$(abspath $(DATA)):/data:ro" migrate python -m jazzbot.charts.loader /data

# Not `make load --dry-run`: make would take --dry-run as its own option (-n).
load-dry: ## Read and validate DATA (default .data) without a database (dev container only)
	cd backend && uv run python -m jazzbot.charts.loader --dry-run "$(abspath $(DATA))"

# RAG passages: one directory per source (source.toml and chunks.jsonl).
RAG_DATA ?= .data/rag

# Host only, after `make up`, with the embedding server running (default: Ollama on the
# host, see EMBED_BASE_URL). Same one-shot service and secret as `make load`, RAG_DATA
# mounted read-only. -e passes EMBED_BASE_URL and EMBED_MODEL through only when set.
ingest: ## Embed the passages of RAG_DATA (default .data/rag) into the database (host, after make up)
	@test -d "$(RAG_DATA)" || { echo "make ingest: $(RAG_DATA) is not a directory" >&2; exit 1; }
	docker compose build api
	docker compose run --rm -e EMBED_BASE_URL -e EMBED_MODEL -v "$(abspath $(RAG_DATA)):/data:ro" migrate python -m jazzbot.rag.ingest /data

ingest-dry: ## Read and validate RAG_DATA (default .data/rag): no database, no embedding server
	cd backend && uv run python -m jazzbot.rag.ingest --dry-run "$(abspath $(RAG_DATA))"

# The release helper: POSIX sh, git, uv and npm.
# None of these targets pushes: each prints the push command instead.
release-dry: ## Print the next version and its changelog section; change nothing
	sh scripts/release.sh --dry-run

release: ## Bump the versions and CHANGELOG.md, commit on release/vX.Y.Z (no push)
	sh scripts/release.sh

tag: ## Tag the merged release commit on main, or the baseline if no tag exists (no push)
	sh scripts/release.sh tag
