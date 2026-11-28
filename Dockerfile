# Build stage — latest stable Rust toolchain (supports edition 2024)
FROM rust:slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy manifests first (layer cache for dependencies)
COPY Cargo.toml ./
COPY Cargo.lock* ./

# Pre-fetch and compile dependencies (cached unless Cargo.toml changes)
RUN mkdir src && \
    echo 'fn main(){}' > src/main.rs && \
    echo 'fn main(){}' > src/storage_gc.rs
RUN cargo build --release --locked --bin atlas-engine --bin storage-gc
RUN rm -rf src

# Copy actual source code and build for real
COPY src ./src

# ── Determinism guard (Phase C0) ─────────────────────────────────────────────
# This build must compile the repository EXACTLY as checked out.
#
# It previously ran two `sed -i` commands that rewrote src/human_brain.rs, so the deployed
# binary was not necessarily built from the source that was reviewed. Both patterns had
# since stopped matching anything — `Duration::from_secs(360)` and `own_sources` no longer
# appear in the tree — which made them a SILENT no-op that would have corrupted the source
# again the moment those shapes reappeared.
#
# Cadence and feed list are now environment configuration
# (ATLAS_INGEST_INTERVAL_SECS, ATLAS_INGEST_FEEDS), so nothing needs rewriting.
#
# A digest of every .rs file is taken before and after compilation and compared. If a
# future change reintroduces build-time source mutation, this fails the build instead of
# silently shipping a different binary.
RUN find src -type f -name '*.rs' | sort | xargs sha256sum > /tmp/src.before

RUN touch src/main.rs
RUN cargo build --release --locked --bin atlas-engine --bin storage-gc

RUN find src -type f -name '*.rs' | sort | xargs sha256sum > /tmp/src.after \
    && diff /tmp/src.before /tmp/src.after \
    && echo "[build] verified: source tree unmodified by the build"

# ─── Runtime stage — minimal Debian with only what's needed ───────────────────
FROM debian:bookworm-slim

# SSL certificates for HTTPS fetching
RUN apt-get update && apt-get install -y \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/atlas-engine /usr/local/bin/atlas-engine
COPY --from=builder /app/target/release/storage-gc /usr/local/bin/storage-gc
COPY start.sh /usr/local/bin/start-atlas.sh
RUN chmod +x /usr/local/bin/start-atlas.sh

# Fly.io uses PORT env var
ENV PORT=8080
EXPOSE 8080

# Run as non-root for security
RUN useradd -r -s /bin/false engine
USER engine

CMD ["/usr/local/bin/start-atlas.sh"]
