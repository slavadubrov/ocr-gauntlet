.DEFAULT_GOAL := help
.PHONY: help setup demo notebook format lint types scan test check

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-8s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies, the Tesseract adapter and the notebooks
	uv sync --locked --extra tesseract --extra notebooks

demo: ## Read two drawn pages with Tesseract; needs the tesseract program
	test -f data/demo/manifest.json || uv run --locked python scripts/make_fixture.py data/demo
	uv run --locked --extra tesseract ocr-gauntlet data/demo/manifest.json \
		--engines tesseract --output results/demo-$$(date +%Y%m%d-%H%M%S).jsonl

notebook: ## Open the first notebook in Jupyter
	uv run --locked --extra tesseract --extra notebooks jupyter notebook notebooks/01_gauntlet.ipynb

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked pyrefly check

scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests; they start no OCR engine and need no network
	uv run --locked pytest -q

check: lint types scan test ## Everything above; run it before a commit
