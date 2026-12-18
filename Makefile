.PHONY: test fmt clippy audit check-all build run

build:
	cargo build --release

test:
	cargo test --release

fmt:
	cargo fmt --check

clippy:
	cargo clippy --release --bin layaserve-api -- -D warnings

audit:
	cargo audit

check-all: test fmt clippy audit

run: build
	./target/release/layaserve-api --port 8080