# One target = one step. `make all` reproduces everything from download to report.
.PHONY: all download process train evaluate sample evaluate-sample products test check

all:
	uv run landcover all
download:
	uv run landcover download
process:
	uv run landcover process
train:
	uv run landcover train
evaluate:
	uv run landcover evaluate
sample:
	uv run landcover sample
evaluate-sample:
	uv run landcover evaluate-sample
products:
	uv run landcover products
test:
	uv run pytest -q
check:
	uv run ruff check src tests
	uv run mypy src
