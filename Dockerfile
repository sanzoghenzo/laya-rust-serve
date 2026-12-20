FROM rust:1-trixie AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    libssl-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY . /app

RUN cargo build --release

FROM debian:trixie-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl3 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/laya-serve /usr/local/bin/laya-serve

WORKDIR /app
EXPOSE 8080

ENV RUST_LOG=info

CMD ["/usr/local/bin/laya-serve", "--model", "/app/models/laya-base", "--port", "8080"]
