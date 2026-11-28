"""HTTP behaviour: tokens, path confinement, 404s, caching headers, CORS."""

from __future__ import annotations

import json
import os
import shutil
import time

import pytest

from conftest import TOKEN, Gateway, _start, gateway_binary


def test_portal_needs_token(gateway):
    assert gateway.get("/")[0] == 401
    status, headers, body = gateway.get(f"/?token={TOKEN}")
    assert status == 200
    assert b"zarr-gateway" in body


def test_portal_shows_root(gateway, fixture_dir):
    status, _, body = gateway.get(f"/?token={TOKEN}")
    assert status == 200
    assert f"<li><code>{fixture_dir}</code></li>".encode() in body


def test_no_directory_listing(gateway):
    assert gateway.get(f"/api/datasets?token={TOKEN}")[0] == 404


def test_wrong_token_rejected(gateway):
    status, _, _ = gateway.get(gateway.url("nc3_classic.nc", token="wrong") + "/.zmetadata")
    assert status == 401


def test_unknown_profile(gateway):
    url = gateway.url("nc3_classic.nc").replace("/python/", "/fortran/")
    assert gateway.get(url + "/.zmetadata")[0] == 404


def test_path_traversal_refused(gateway, fixture_dir):
    for evil in ("../../etc/passwd", "/etc/passwd", "sub/../../x"):
        assert gateway.get(gateway.url(evil) + "/.zmetadata")[0] == 403, evil
    link = fixture_dir / "escape.nc"
    if not link.exists():
        os.symlink("/etc/hostname", link)
    try:
        assert gateway.get(gateway.url("escape.nc") + "/.zmetadata")[0] == 403
    finally:
        link.unlink()
    assert gateway.get(gateway.url("does-not-exist.nc") + "/.zmetadata")[0] == 404


def test_outside_is_403_whether_it_exists_or_not(gateway):
    # Same answer for an existing and a missing file outside the served
    # directories, so the gateway cannot be used to probe the file system.
    assert gateway.get(gateway.url_for("/etc/hostname") + "/.zmetadata")[0] == 403
    assert gateway.get(gateway.url_for("/no/such/file.nc") + "/.zmetadata")[0] == 403


def test_url_needs_zarr_suffix(gateway):
    url = gateway.url("nc3_classic.nc")
    assert url.endswith("/nc3_classic.zarr")
    assert gateway.get(url.removesuffix(".zarr") + ".nc/.zmetadata")[0] == 404
    assert gateway.get(url)[0] == 200  # the store root answers with .zmetadata
    assert gateway.get(url + "/")[0] == 200


@pytest.fixture(scope="module")
def two_roots(tmp_path_factory, fixture_dir):
    base = tmp_path_factory.mktemp("roots")
    a, b = base / "a", base / "b" / "run.zarr"
    a.mkdir()
    b.mkdir(parents=True)
    shutil.copy(fixture_dir / "nc3_classic.nc", a / "x.nc")
    shutil.copy(fixture_dir / "nc3_classic.nc", b / "y.nc")
    shutil.copy(fixture_dir / "nc3_classic.nc", base / "outside.nc")
    proc, url = _start(gateway_binary(), [a, base / "b"], ["--token", TOKEN])
    yield Gateway(url, base)
    proc.terminate()
    proc.wait(timeout=10)


def test_several_directories(two_roots):
    ok = lambda name: two_roots.get(two_roots.url(name) + "/.zmetadata")[0]
    assert ok("a/x.nc") == 200
    assert ok("b/run.zarr/y.nc") == 200  # a directory called *.zarr is fine
    assert ok("outside.nc") == 403  # next to the served directories, not under them
    status, _, body = two_roots.get(f"/?token={TOKEN}")
    assert body.count(b"<li><code>") == 2


def test_unknown_keys_are_404(gateway):
    base = gateway.url("nc4_shuffle_zlib.nc", "browser")
    # Keys gridlook probes for ICON and HEALPix grids.
    for key in ("vertex_of_cell/.zattrs", "crs/.zarray", "tas/9.0.0", "tas/0.0", "tas/a.b.c"):
        assert gateway.get(f"{base}/{key}")[0] == 404, key


def test_store_root_serves_consolidated_metadata(gateway):
    base = gateway.url("nc3_classic.nc", "browser")
    for url in (base, base + "/"):
        status, headers, body = gateway.get(url)
        assert status == 200
        assert json.loads(body)["zarr_consolidated_format"] == 1


def test_etag_and_not_modified(gateway):
    url = gateway.url("nc4_shuffle_zlib.nc", "browser") + "/tas/0.0.0"
    status, headers, body = gateway.get(url)
    assert status == 200 and body
    etag = headers["etag"] if "etag" in headers else headers["ETag"]
    assert "private" in headers.get("cache-control", headers.get("Cache-Control", ""))
    status, _, body = gateway.get(url, headers={"If-None-Match": etag})
    assert status == 304 and body == b""


def test_head_request(gateway):
    url = gateway.url("nc4_shuffle_zlib.nc", "python") + "/tas/0.0.0"
    _, _, body = gateway.get(url)
    status, headers, head_body = gateway.get(url, method="HEAD")
    assert status == 200
    assert head_body == b""
    assert int(headers.get("content-length", headers.get("Content-Length"))) == len(body)


def test_cors_and_private_network_preflight(gateway):
    url = gateway.url("nc3_classic.nc", "browser") + "/.zmetadata"
    _, headers, _ = gateway.get(url, headers={"Origin": "https://gridlook.pages.dev"})
    lower = {k.lower(): v for k, v in headers.items()}
    assert lower["access-control-allow-origin"] == "*"
    status, headers, _ = gateway.get(url, method="OPTIONS", headers={
        "Origin": "https://gridlook.pages.dev",
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Private-Network": "true",
    })
    lower = {k.lower(): v for k, v in headers.items()}
    assert status == 200
    assert lower.get("access-control-allow-private-network") == "true"


def test_unwritten_chunks(gateway):
    base = gateway.url("nc4_unallocated.nc", "python")
    # With _FillValue: unwritten chunks are 404, clients use the fill value.
    assert gateway.get(base + "/with_fill/5.0.0")[0] == 404
    # Without _FillValue: served filled with HDF5's fill value.
    assert gateway.get(base + "/default_fill/2.0.0")[0] == 200


def test_changed_file_is_reopened(gateway, fixture_dir):
    target = fixture_dir / "changing.nc"
    shutil.copy(fixture_dir / "nc3_single_record.nc", target)
    try:
        url = gateway.url("changing.nc", "python") + "/.zmetadata"
        first = json.loads(gateway.get(url)[2])
        assert "s/.zarray" in first["metadata"]
        shutil.copy(fixture_dir / "nc3_cdf5.nc", target)
        time.sleep(5.5)  # descriptions are revalidated every 5 s
        second = json.loads(gateway.get(url)[2])
        assert "u4/.zarray" in second["metadata"]
    finally:
        target.unlink()


def test_openapi_and_docs(gateway):
    status, headers, body = gateway.get("/openapi.json")  # no token needed
    assert status == 200
    assert headers["content-type"].startswith("application/json")
    spec = json.loads(body)
    assert spec["openapi"].startswith("3.1")
    assert "/z/{token}/{profile}/{path}" in spec["paths"]
    status, _, body = gateway.get("/docs")
    assert status == 200
    assert b"openapi.json" in body


def test_store_names(gateway, fixture_dir):
    for name in ("dup.nc", "dup.grib2"):
        shutil.copy(fixture_dir / ("nc3_classic.nc" if name.endswith(".nc") else "grib_multi.grib2"),
                    fixture_dir / name)
    shutil.copy(fixture_dir / "grib_multi.grib2", fixture_dir / "ICMGG+000000")
    try:
        root = str(fixture_dir)
        get = lambda store: gateway.get(f"{gateway.base}/z/{TOKEN}/python{root}/{store}/.zmetadata")[0]
        assert get("nc3_classic.zarr") == 200
        assert get("nc3_classic.nc.zarr") == 200         # the explicit form still works
        assert get("ICMGG+000000.zarr") == 200            # no extension
        assert get("dup.zarr") == 409                     # dup.nc or dup.grib2?
        assert get("dup.nc.zarr") == 200 and get("dup.grib2.zarr") == 200
    finally:
        for name in ("dup.nc", "dup.grib2", "ICMGG+000000"):
            (fixture_dir / name).unlink()
