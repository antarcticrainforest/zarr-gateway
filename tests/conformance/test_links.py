"""Config file, public prefixes and signed links, end to end."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.parse

import pytest
import xarray as xr

from conftest import TOKEN, Gateway, _start, gateway_binary

KEY = "k" * 40


def write_config(path, text):
    path.write_text(text)
    os.chmod(path, 0o600)
    return path


@pytest.fixture(scope="module")
def site(tmp_path_factory, fixture_dir):
    """Two served directories, one public prefix, links on."""
    base = tmp_path_factory.mktemp("site")
    for d in ("work", "pool/pub", "pool/private"):
        (base / d).mkdir(parents=True)
    for d in ("work", "pool/pub", "pool/private"):
        shutil.copy(fixture_dir / "nc4_shuffle_zlib.nc", base / d / "tas.nc")
    config = write_config(base / "gateway.toml", f"""
token = "{TOKEN}"
dirs = ["work", "pool"]
public = ["pool/pub"]

[links]
allow_public = true
default_expiry = 7
max_expiry = 30
key = "{KEY}"
""")
    proc, url = _start(gateway_binary(), [], ["--config", str(config)])
    yield Gateway(url, base), config
    proc.terminate()
    proc.wait(timeout=10)


def run_link(config, *args):
    return subprocess.run([str(gateway_binary()), "link", "--config", str(config), *args],
                          capture_output=True, text=True, timeout=60)


def test_public_prefix_needs_no_token(site):
    gw, _ = site
    status, headers, _ = gw.get(gw.url("pool/pub/tas.nc", token="-") + "/.zmetadata")
    assert status == 200
    assert headers["cache-control"].startswith("public")
    # Missing files under a public prefix say so ...
    assert gw.get(gw.url("pool/pub/missing.nc", token="-") + "/.zmetadata")[0] == 404


def test_private_files_need_the_token(site):
    gw, _ = site
    assert gw.get(gw.url("pool/private/tas.nc", token="-") + "/.zmetadata")[0] == 401
    status, headers, _ = gw.get(gw.url("pool/private/tas.nc") + "/.zmetadata")
    assert status == 200
    assert headers["cache-control"].startswith("private")
    # ... everything else is a plain 401 without the token, existing or not.
    for name in ("pool/private/missing.nc", "/etc/hostname", "/no/such.nc"):
        assert gw.get(gw.url(name, token="-") + "/.zmetadata")[0] == 401, name


def test_link_command_and_reading_through_the_link(site):
    gw, config = site
    out = run_link(config, str(gw.root / "work/tas.nc"), "--expires", "1", "--json",
                   "--base-url", gw.base)
    assert out.returncode == 0, out.stderr
    [made] = json.loads(out.stdout)
    assert made["browser"].endswith("/browser/tas.zarr")
    assert 86_000 < made["expires_at"] - time.time() <= 86_400
    status, headers, _ = gw.get(made["browser"] + "/.zmetadata")
    assert status == 200
    assert headers["cache-control"].startswith("public")
    ds = xr.open_zarr(made["python"], consolidated=True, zarr_format=2)
    assert "tas" in ds


def test_tampered_link_is_refused(site):
    gw, config = site
    [made] = json.loads(run_link(config, str(gw.root / "work/tas.nc"), "--json",
                                 "--base-url", gw.base).stdout)
    link = made["browser"].split("/s/")[1].split("/")[0]
    payload, sig = link.split(".")
    forged = made["browser"].replace(link, payload[:-2] + "AA." + sig)
    assert gw.get(forged + "/.zmetadata")[0] == 403
    other = made["browser"].replace(sig, sig[:-2] + ("AA" if sig[-2:] != "AA" else "BB"))
    assert gw.get(other + "/.zmetadata")[0] == 403


def test_expired_link_is_gone(site):
    gw, config = site
    [made] = json.loads(run_link(config, str(gw.root / "work/tas.nc"), "--expires", "0.00001",
                                 "--json", "--base-url", gw.base).stdout)
    time.sleep(1.5)
    assert gw.get(made["browser"] + "/.zmetadata")[0] == 410


def test_link_limits(site):
    gw, config = site
    assert run_link(config, str(gw.root / "work/tas.nc"), "--expires", "31").returncode == 2
    assert run_link(config, str(gw.root / "work/tas.nc"), "--expires", "-1").returncode == 2
    assert run_link(config, "/etc/hostname").returncode == 2


def post_link(gw, body, token=TOKEN):
    import urllib.request
    req = urllib.request.Request(f"{gw.base}/api/links?token={urllib.parse.quote(token)}",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_api_creates_links(site):
    gw, _ = site
    status, made = post_link(gw, {"path": str(gw.root / "work/tas.nc"), "expires": 2})
    assert status == 200, made
    assert gw.get(gw.base + made["browser"] + "/.zmetadata")[0] == 200
    assert post_link(gw, {"path": str(gw.root / "work/tas.nc")}, token="wrong")[0] == 401
    assert post_link(gw, {"path": str(gw.root / "work/tas.nc"), "expires": 60})[0] == 400
    assert post_link(gw, {"path": str(gw.root / "work/tas.nc"), "expires": 0})[0] == 400
    assert post_link(gw, {"path": "/etc/hostname"})[0] == 403
    assert post_link(gw, {"path": str(gw.root / "work/nope.nc")})[0] == 404


def test_links_off(tmp_path, fixture_dir):
    config = write_config(tmp_path / "gw.toml", f'token = "{TOKEN}"\ndirs = ["{fixture_dir}"]\n')
    proc, url = _start(gateway_binary(), [], ["--config", str(config)])
    try:
        gw = Gateway(url, fixture_dir)
        assert post_link(gw, {"path": str(fixture_dir / "nc3_classic.nc")})[0] == 403
        assert gw.get(f"{url}/s/abc.def/python/x.nc.zarr/.zmetadata")[0] == 403
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert run_link(config, str(fixture_dir / "nc3_classic.nc")).returncode == 2


def test_never_expiring_links_when_allowed(tmp_path, fixture_dir):
    key_file = tmp_path / "keys" / "link.key"
    config = write_config(tmp_path / "gw.toml", f"""
dirs = ["{fixture_dir}"]
[links]
allow_public = true
max_expiry = -1
key_file = "{key_file}"
""")
    out = run_link(config, str(fixture_dir / "nc3_classic.nc"), "--expires", "-1", "--json")
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)[0]["expires_at"] is None
    assert oct(key_file.stat().st_mode & 0o777) == "0o600"


def test_config_with_secret_must_be_private(tmp_path, fixture_dir):
    config = tmp_path / "gw.toml"
    config.write_text(f'token = "{TOKEN}"\ndirs = ["{fixture_dir}"]\n')
    os.chmod(config, 0o644)
    out = subprocess.run([str(gateway_binary()), "serve", "--config", str(config)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 2
    assert "chmod 600" in out.stderr


def test_public_prefix_outside_dirs_is_refused(tmp_path, fixture_dir):
    config = write_config(tmp_path / "gw.toml", f'dirs = ["{fixture_dir}"]\npublic = ["{tmp_path}"]\n')
    out = subprocess.run([str(gateway_binary()), "serve", "--config", str(config),
                          "--bind", "127.0.0.1:0"], capture_output=True, text=True, timeout=30)
    assert out.returncode == 2
    assert "not inside a served directory" in out.stderr


def test_environment_variables_in_config(tmp_path, fixture_dir):
    # Readable by others: the token comes from the environment, not the file.
    config = tmp_path / "gw.toml"
    config.write_text('token = "${ZG_TEST_TOKEN}"\n'
                      'dirs = ["${ZG_TEST_DIR}"]\n'
                      '[links]\nallow_public = true\nkey = "${ZG_TEST_KEY}"\n'
                      'max_expiry = "${ZG_TEST_MAX:--1}"\n')
    os.chmod(config, 0o644)
    env = {**os.environ, "ZG_TEST_TOKEN": "from-env", "ZG_TEST_DIR": str(fixture_dir),
           "ZG_TEST_KEY": KEY}
    proc, url = _start(gateway_binary(), [], ["--config", str(config)], env=env)
    try:
        gw = Gateway(url, fixture_dir)
        assert gw.get(gw.url("nc3_classic.nc", token="from-env") + "/.zmetadata")[0] == 200
        assert gw.get(gw.url("nc3_classic.nc") + "/.zmetadata")[0] == 401
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    out = subprocess.run([str(gateway_binary()), "link", "--config", str(config), "--json",
                          "--expires", "-1", str(fixture_dir / "nc3_classic.nc")],
                         capture_output=True, text=True, timeout=60, env=env)
    assert out.returncode == 0, out.stderr

    del env["ZG_TEST_DIR"]
    out = subprocess.run([str(gateway_binary()), "serve", "--config", str(config)],
                         capture_output=True, text=True, timeout=30, env=env)
    assert out.returncode == 2
    assert "ZG_TEST_DIR is not set" in out.stderr


def test_public_on_the_command_line(tmp_path, fixture_dir):
    pub = tmp_path / "pub"
    pub.mkdir()
    shutil.copy(fixture_dir / "nc3_classic.nc", pub / "open.nc")
    shutil.copy(fixture_dir / "nc3_classic.nc", tmp_path / "closed.nc")
    proc, url = _start(gateway_binary(), [tmp_path], ["-p", str(pub), "-t", TOKEN])
    try:
        gw = Gateway(url, tmp_path)
        assert gw.get(gw.url("pub/open.nc", token="-") + "/.zmetadata")[0] == 200
        assert gw.get(gw.url("closed.nc", token="-") + "/.zmetadata")[0] == 401
        assert gw.get(gw.url("closed.nc") + "/.zmetadata")[0] == 200
    finally:
        proc.terminate()
        proc.wait(timeout=10)
