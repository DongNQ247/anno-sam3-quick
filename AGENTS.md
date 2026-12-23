# Working on anno-sam3

Command-line tool that labels images for YOLO: SAM3 finds boxes from text prompts, and an optional judge scores them.
`README.md` (in Vietnamese) describes the behavior users rely on. When behavior changes, update it in the same change.

## Checks

All three must pass before a commit:

```bash
uv run --frozen pytest -q
uv run --frozen ruff check
uv run --frozen mypy
```

- Fix the code instead of adding `noqa` or `type: ignore` or relaxing a rule in `pyproject.toml`. Ask first if there is no other way.
- The tests need no GPU, network, checkpoint or API key. Keep it that way: use fake SAM3 models, judges and agent CLIs.

## Rules

- **Cache:** `tests/test_cache_guard.py` pins what files in a user's `work/cache/` depend on. If it fails, existing caches no longer match, and paid judges would charge again. Do not update a hash just to make it pass: get approval, then follow the assertion message.
- **Secrets:** never open a project's `.env` or print a key. Error text goes through `env.mask` in full; do not shorten it first.
- **Agent CLIs:** every call goes through `agent.ask`, with the judge key names from `.env` in `hide`, so the agent does not receive them.
- **Outside services:** `doctor --online`, `compile`, and `preview` or `run` with a judge call real services that may cost money. Ask before running them.
- **User input:** `data.yaml`, `prompts.yaml`, `config.json` and judge replies can be malformed. Report an error that names the file or the service; never replace a bad value silently.

## Changes to detection

The tests use a fake SAM3. After a change to `detect.py`, `geometry.py`, `run.py` or the `sam3`/`torch` versions, compare real output (needs a GPU and the checkpoint):

1. Make two copies of a sample project with `judge.engine` set to `none` and no `work/` folder.
2. Run `anno-sam3 preview 3` in one copy with the old code and in the other with the new code.
3. Compare `entries` in `work/cache/**/*.json` and the images in `work/preview/`. They must be identical unless the change is meant to alter boxes.
