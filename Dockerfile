FROM rust:1-bookworm AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    libssl-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY . /app

RUN cargo build --release

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl3 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/layaserve-api /usr/local/bin/layaserve-api

WORKDIR /app
EXPOSE 8080

ENV RUST_LOG=info

CMD ["/usr/local/bin/layaserve-api", "--model", "/app/models/laya-base", "--port", "8080"]
