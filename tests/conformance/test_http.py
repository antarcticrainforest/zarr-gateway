"""HTTP behaviour: tokens, path confinement, 404s, caching headers, CORS."""

from __future__ import annotations

import json
import os
import shutil
import time

from conftest import TOKEN


def test_portal_needs_token(gateway):
    assert gateway.get("/")[0] == 401
    status, headers, body = gateway.get(f"/?token={TOKEN}")
    assert status == 200
    assert b"zarr-gateway" in body


def test_listing(gateway, fixture_dir):
    assert gateway.get("/api/datasets?token=nope")[0] == 401
    status, _, body = gateway.get(f"/api/datasets?token={TOKEN}")
    assert status == 200
    listing = json.loads(body)
    paths = {d["path"]: d for d in listing["datasets"]}
    assert paths["nc4_shuffle_zlib.nc"]["format"] == "netcdf4/hdf5"
    assert paths["nc3_classic.nc"]["format"] == "netcdf3"
    assert paths["grib_multi.grib2"]["format"] == "grib"
    assert paths["nc3_classic.nc"]["id"] == gateway.dataset_id("nc3_classic.nc")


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
