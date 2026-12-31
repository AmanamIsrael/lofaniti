# syntax=docker/dockerfile:1

FROM rust:1-slim-bookworm AS builder
WORKDIR /src

# Copy only files needed to compile lofaniti-server (embedded 1.05 MB weights included)
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY weights ./weights

RUN cargo build --release --locked -p lofaniti-server

FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=builder /src/target/release/lofaniti-server /usr/local/bin/lofaniti-server

ENV LOFANITI_ADDR=0.0.0.0:8088 \
    LOFANITI_PRESET=balanced

EXPOSE 8088

HEALTHCHECK --interval=15s --timeout=3s --start-period=2s --retries=3 \
    CMD ["/usr/local/bin/lofaniti-server", "--healthcheck"]

ENTRYPOINT ["/usr/local/bin/lofaniti-server"]
