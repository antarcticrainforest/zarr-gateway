# The zarr-gateway demo in one container: demo/run.sh starts the gateway and
# nginx with the page and gridlook. Built and started by demo/compose.yaml;
# see demo/README.md.

FROM rust:1-trixie AS build
# HDF5 is built from source and linked statically; it needs CMake 3.26 or
# newer, which rules out bookworm (3.25).
RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked --bin zarr-gateway \
 && cp target/release/zarr-gateway /zarr-gateway

FROM debian:trixie-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends nginx curl unzip ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# The gateway refuses to run as root.
RUN useradd --system --uid 10001 --home-dir /app --shell /usr/sbin/nologin zarr
COPY --from=build /zarr-gateway /usr/local/bin/zarr-gateway
COPY demo /app/demo
# demo/run: downloads, link key, logs. A volume in compose.yaml, so it
# survives rebuilds; created here so the volume starts out owned by zarr.
RUN rm -rf /app/demo/run && mkdir /app/demo/run && chown zarr: /app/demo/run
USER zarr
WORKDIR /app
EXPOSE 8080
ENTRYPOINT ["/app/demo/run.sh", "--listen", "0.0.0.0:8080", "--bin", "/usr/local/bin/zarr-gateway"]
# The directories to serve; compose passes the one it mounts.
CMD ["/data"]
