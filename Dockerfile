FROM rust:1.75-bookworm AS builder

WORKDIR /app

# Install required packages for building Rust projects
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libssl-dev \
    libssl1.1 \
    pkg-config \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy source code
COPY . /app

# Build the project
RUN cargo build --release --features api

# Create final image
FROM debian:bookworm-slim

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl3 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy the binary from builder stage
COPY --from=builder /app/target/release/layaserve-api /usr/local/bin/laya

# Set the working directory and expose the port
WORKDIR /app
EXPOSE 8080

# Set environment variables
ENV RUST_LOG=info
ENV CARGO_HOME=/root/.cargo
ENV CARGO_TARGET_DIR=/app/target

# Set the working directory
WORKDIR /app

# Run the server
CMD ["/usr/local/bin/laya"]