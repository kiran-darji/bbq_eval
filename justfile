# List available commands
default:
    @just --list

# Install/sync dependencies
sync:
    uv sync

# Run the CLI entry point
run *args:
    uv run bbq_eval {{args}}

# Lint and check formatting
lint:
    uv run ruff check .
    uv run ruff format --check .

# Auto-format and fix lint issues
fmt:
    uv run ruff format .
    uv run ruff check --fix .

# Run tests
test *args:
    uv run pytest {{args}}

# Remove caches and build artifacts
clean:
    rm -rf .pytest_cache .ruff_cache dist build
    find . -type d -name __pycache__ -prune -exec rm -rf {} +
