# laya-rust-serve

A **jev-compatible** REST API for the [Laya](https://crates.io/crates/laya) typed-decision model
(ModernBERT-large + RL decision head), implementing the
[System One API](https://docs.typesafe.ai/api/system-one.md).

Endpoints:
- `POST /v1/systemone` — typed decision inference
- `GET /v1/models` — model metadata

Model files are downloaded automatically from HuggingFace (`convaiinnovations/laya`) at
startup if missing.

## Quick start

```bash
# Build
cargo build --release

# Run server (port 8080, model at models/laya-base)
./target/release/layaserve-api --port 8080 --model models/laya-base

# Or with Docker
docker build -t laya-serve .
docker run -p 8080:8080 laya-serve
```

## API

### POST /v1/systemone

```json
{
  "model": "jev-latest",
  "state": "I was charged twice for order #4417. Please refund.",
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which team owns this?",
      "criteria": {
        "billing": "payments, refunds",
        "technical": "bugs, outages",
        "sales": "pricing, contracts"
      }
    },
    "urgency": {
      "type": "score",
      "instructions": "How urgent?",
      "criteria": ["not urgent", "low", "normal", "high", "critical"]
    },
    "needs_human": {
      "type": "noul",
      "instructions": "A human must handle this."
    }
  }
}
```

### GET /v1/models

```json
{
  "models": [
    {
      "name": "jev-latest",
      "description": "General-purpose system one model.",
      "release_date": "2026-09-15"
    }
  ]
}
```

## Configuration

Environment variables:
- `LAYA_MODEL_DIR` — model directory (default: `models/laya-base`)
- `LAYA_API_PORT` — HTTP port (default: 8080)

CLI flags:
```bash
./target/release/layaserve-api --model models/laya-base --port 8080
```

## Development toolchain

This project uses:
- **rustfmt** — code formatting (`cargo fmt`)
- **clippy** — lints (`cargo clippy -- -D warnings`)
- **cargo-audit** — dependency vulnerability scanning (`cargo audit`)

Install components:
```bash
rustup component add rustfmt clippy
cargo install cargo-audit --locked
```

## Pre-commit hook

The repo ships a pre-commit hook at `.githooks/pre-commit`. Install it (one-time):

```bash
git config core.hooksPath .githooks
```

Now `git commit` runs the following checks:
1. `cargo test --release`
2. `cargo fmt --check`
3. `cargo clippy --release --bin layaserve-api -- -D warnings`
4. `cargo audit`

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs the same four checks on every push and PR.

## Tests

```bash
cargo test --release
```

The unit tests cover request/response serialization and question-type parsing.

## License

Apache-2.0 (matching upstream laya model).