# laya-rust-serve

A **jev-compatible** REST API for the [Laya](https://crates.io/crates/laya) typed-decision model
(ModernBERT-large + RL decision head), implementing the
[System One API](https://docs.typesafe.ai/api/system-one).

Model files are downloaded automatically from the `typed-decisions/` subfolder of the HuggingFace
repo `convaiinnovations/laya` at startup if missing.

## Quick start

After cloning, install git hooks with

```shell
mise init
```

Build and run server (port 8080, model at models/laya-base)

```shell
mise start
```

## Configuration

Environment variables:
- `LAYA_MODEL_DIR` — model directory (default: `models/laya-base`)
- `LAYA_API_PORT` — HTTP port (default: 8080)

CLI flags:
```bash
./target/release/laya-serve --model models/laya-base --port 8080
```

## Development

This project uses [mise](https://mise.jdx.dev/) for tool versions and tasks (see `mise.toml`).

Run `mise task` to see the available commands, `mise run` to interactively select which to run, or `mise <command name>` for a direct run.
