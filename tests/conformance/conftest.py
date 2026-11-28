"""Shared fixtures: generate the test files and run one gateway over them.

The binary is taken from $ZG_BIN, else target/release, else target/debug.
The gateway refuses to run as root, so run the suite as a normal user.
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TOKEN = "conformance-token"


def gateway_binary() -> Path:
    if os.environ.get("ZG_BIN"):
        return Path(os.environ["ZG_BIN"])
    for profile in ("release", "debug"):
        candidate = REPO / "target" / profile / "zarr-gateway"
        if candidate.exists():
            return candidate
    pytest.exit("zarr-gateway binary not found: run `cargo build` or set ZG_BIN", 2)


@pytest.fixture(scope="session")
def fixture_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("fixtures")
    # In a subprocess: netCDF4 and h5py may bundle different HDF5 builds,
    # and loading both into one process can crash it.
    subprocess.run([sys.executable, str(HERE / "make_fixtures.py"), str(out)], check=True,
                   stdout=subprocess.DEVNULL)
    return out


class Gateway:
    def __init__(self, base: str, root: Path):
        self.base = base
        self.root = root

    @staticmethod
    def dataset_id(relative: str) -> str:
        return base64.urlsafe_b64encode(relative.encode()).decode().rstrip("=")

    def url(self, relative: str, profile: str = "python", token: str = TOKEN) -> str:
        return f"{self.base}/z/{token}/{profile}/{self.dataset_id(relative)}"

    def get(self, path: str, headers: dict | None = None, method: str = "GET"):
        """Return (status, headers, body) without raising on HTTP errors."""
        req = urllib.request.Request(
            path if path.startswith("http") else self.base + path,
            headers=headers or {},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()


def _start(binary: Path, root: Path, extra: list[str]):
    if os.geteuid() == 0:
        pytest.exit("run the conformance suite as a normal user (the gateway refuses root)", 2)
    proc = subprocess.Popen(
        [str(binary), "serve", str(root), "--bind", "127.0.0.1:0", *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.time() + 30
    base = None
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("Portal:"):
            url = line.split()[1]
            base = url.split("/?")[0]
            break
    if base is None:
        proc.kill()
        raise RuntimeError("gateway did not start:\n" + (proc.stdout.read() or ""))
    return proc, base


@pytest.fixture(scope="session")
def gateway(fixture_dir) -> Gateway:
    proc, base = _start(gateway_binary(), fixture_dir, ["--token", TOKEN])
    yield Gateway(base, fixture_dir)
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture(scope="session")
def binary() -> Path:
    return gateway_binary()
