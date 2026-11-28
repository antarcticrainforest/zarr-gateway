# zarr-gateway development commands. Run `just` to list them.
#
# Overrides: ZG_BIND (default 127.0.0.1:8321) and ZG_TOKEN (default "dev").
# Python: .venv if it exists (`just venv`), otherwise python3 from PATH,
# which inside `nix develop` already has the test dependencies.

set shell := ["bash", "-euo", "pipefail", "-c"]

bind := env("ZG_BIND", "127.0.0.1:8321")
token := env("ZG_TOKEN", "dev")
python := if path_exists(".venv/bin/python") == "true" { ".venv/bin/python" } else { "python3" }
bin := "target/release/zarr-gateway"
bench_dir := "target/bench"
just := just_executable()

# List all recipes
default:
    @{{just}} --list --unsorted

# Debug build
[group('build')]
build:
    cargo build

# Release build: target/release/zarr-gateway
[group('build')]
release:
    cargo build --release

# Release binary for older glibc such as Levante's 2.28 (needs cargo-zigbuild and zig)
[group('build')]
dist:
    cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28
    @echo "-> target/x86_64-unknown-linux-gnu/release/zarr-gateway"

# Type-check all crates and tests without producing binaries
[group('build')]
check:
    cargo check --workspace --all-targets

# Format all code
[group('build')]
fmt:
    cargo fmt --all

# Fail if code is not formatted (as in CI)
[group('build')]
fmt-check:
    cargo fmt --all --check

# Clippy with warnings as errors (as in CI)
[group('build')]
lint:
    cargo clippy --workspace --all-targets -- -D warnings

# Build and open the API docs
[group('build')]
doc:
    cargo doc --workspace --no-deps --open

# Remove build output and test leftovers (keeps .venv)
[group('build')]
clean:
    cargo clean
    rm -rf .pytest_cache tests/conformance/fixtures

# Serve DIR with a fixed token, so links stay valid across restarts
[group('run')]
serve dir *args: release
    {{bin}} serve {{quote(dir)}} --bind {{bind}} --token {{token}} {{args}}

# Like serve, but rebuild and restart on changes to code or the portal page (needs watchexec)
[group('run')]
dev dir *args:
    watchexec -r -e rs,html,toml -- cargo run -- serve {{quote(dir)}} --bind {{bind}} --token {{token}} {{args}}

# Show what the gateway makes of FILES (add --json for the full description)
[group('run')]
inspect +files:
    cargo run --release -q -- inspect {{files}}

# Dataset id for PATH, relative to the served directory
[group('run')]
id path:
    @{{python}} -c 'import base64, sys; print(base64.urlsafe_b64encode(sys.argv[1].encode()).decode().rstrip("="))' {{quote(path)}}

# Zarr URL for PATH on a running `just serve` / `just dev` (PROFILE: python or browser)
[group('run')]
url path profile="python":
    @echo "http://{{bind}}/z/{{token}}/{{profile}}/$({{just}} id {{quote(path)}})"

# Rust unit tests (extra ARGS go to cargo test)
[group('test')]
test *args:
    cargo test --workspace {{args}}

# Create .venv with the Python test dependencies (not needed inside `nix develop`)
[group('test')]
venv:
    python3 -m venv .venv
    .venv/bin/pip install -q -r tests/conformance/requirements.txt

# Conformance suite against the release binary; run as a normal user, not root (ARGS go to pytest)
[group('test')]
conformance *args: release
    ZG_BIN={{bin}} {{python}} -m pytest tests/conformance -q {{args}}

# Everything CI runs
[group('test')]
ci: fmt-check lint test conformance

# Create the benchmark files in target/bench
[group('bench')]
bench-data:
    {{python}} bench/make_bench_data.py {{bench_dir}}

# Replay gridlook's request pattern against FILE in target/bench (ARGS go to replay.py, e.g. --steps 2)
[group('bench')]
bench file="small.nc" profile="browser" *args: release
    #!/usr/bin/env bash
    set -euo pipefail
    [ -f {{bench_dir}}/{{file}} ] || {{just}} bench-data
    port=8399
    {{bin}} serve {{bench_dir}} --bind 127.0.0.1:$port --token bench >/dev/null 2>&1 &
    pid=$!
    trap 'kill $pid 2>/dev/null' EXIT
    for _ in $(seq 50); do
        curl -sf "http://127.0.0.1:$port/healthz" >/dev/null && break
        sleep 0.1
    done
    id=$({{just}} id {{quote(file)}})
    {{python}} bench/replay.py "http://127.0.0.1:$port/z/bench/{{profile}}/$id" {{args}}

# Benchmark all bench files with both profiles
[group('bench')]
bench-all: release
    @for f in small.nc small.grib2 large.grib2; do for p in python browser; do echo "== $f ($p)"; {{just}} --no-deps bench $f $p; done; done
