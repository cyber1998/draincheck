## What and why

<!-- What does this change, and why is it needed? Link the issue: "Fixes #123". -->

## How it was tested

<!-- Tests added or run. For bug fixes, the test or scenario that reproduces the bug. -->

## Checklist

- [ ] `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy` and `uv run pytest` pass
- [ ] Tests cover the change
- [ ] New source files have the SPDX license header
- [ ] New dependencies are explained above
- [ ] `CHANGELOG.md` updated under **Unreleased** (if user-visible)
- [ ] Nothing in this change reaches a non-local RPC, a real key or a live third-party service
  (the opt-in Claude client excepted)
- [ ] I have signed the [CLA](https://github.com/cyber1998/draincheck/blob/main/CLA.md)
