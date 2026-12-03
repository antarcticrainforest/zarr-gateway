"""kerchunk references served by the gateway must read like fsspec reads them.

The references come from make_references.py: JSON and Parquet references
for netCDF4 and netCDF3 test files, inline data, GRIB messages, and a few
that must fail (an unknown codec, files outside the served directory).
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.parse
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from conftest import HERE, TOKEN, _start, gateway_binary

pytest.importorskip("kerchunk")
fsspec = pytest.importorskip("fsspec")

NETCDF4 = ["nc4_shuffle_zlib", "nc4_contiguous", "nc4_big_endian", "nc4_partial_edges",
           "nc4_data_first", "inline"]


@pytest.fixture(scope="session")
def refs(fixture_dir) -> Path:
    # In a subprocess, like the fixtures: kerchunk loads h5py.
    subprocess.run([sys.executable, str(HERE / "make_references.py"), str(fixture_dir)],
                   check=True, stdout=subprocess.DEVNULL)
    return fixture_dir / "refs"


def url(gateway, path: Path, profile: str = "python", token: str = TOKEN) -> str:
    """The store with its full file name (refs.json.zarr): a .json and a
    .parq of the same name sit side by side here."""
    return f"{gateway.base}/z/{token}/{profile}{urllib.parse.quote(str(path))}.zarr"


def served(store_url: str) -> xr.Dataset:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return xr.open_zarr(store_url, consolidated=True, zarr_format=2).load()


def direct(path: Path) -> xr.Dataset:
    """What fsspec's reference file system reads from the same references."""
    fs = fsspec.filesystem("reference", fo=str(path), remote_protocol="file")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return xr.open_zarr(fs.get_mapper(""), consolidated=False, zarr_format=2).load()


@pytest.mark.parametrize("layout", ["json", "parq"])
@pytest.mark.parametrize("name", NETCDF4)
def test_netcdf4_references(gateway, refs, name, layout):
    path = refs / f"{name}.{layout}"
    xr.testing.assert_identical(served(url(gateway, path)), direct(path))


@pytest.mark.parametrize("name", ["nc3_classic", "nc3_64bit"])
def test_netcdf3_references(gateway, refs, name):
    path = refs / f"{name}.json"
    xr.testing.assert_identical(served(url(gateway, path)), direct(path))


@pytest.mark.parametrize("layout", ["json", "parq"])
def test_browser_profile(gateway, refs, layout):
    path = refs / f"nc4_shuffle_zlib.{layout}"
    xr.testing.assert_identical(served(url(gateway, path, "browser")), direct(path))


@pytest.mark.parametrize("layout", ["json", "parq"])
def test_grib_references(gateway, refs, layout):
    pytest.importorskip("eccodes")
    path = refs / f"grib.{layout}"
    got, want = served(url(gateway, path)), direct(path)
    # The gateway decodes GRIB to float32, ecCodes to float64.
    xr.testing.assert_allclose(got, want, rtol=1e-6)
    assert got.coords.equals(want.coords)


def test_gribscan_codec(gateway, refs):
    pytest.importorskip("eccodes")
    got = served(url(gateway, refs / "gribscan.json"))
    want = served(url(gateway, refs / "grib.json"))
    xr.testing.assert_identical(got, want)


def test_short_store_names(gateway, refs):
    # nc3_classic.json is the only nc3_classic.* here.
    xr.testing.assert_identical(
        served(gateway.url_for(str(refs / "nc3_classic.json"))),
        direct(refs / "nc3_classic.json"),
    )
    # nc4_shuffle_zlib.json and nc4_shuffle_zlib.parq both answer to the short name.
    status, _, body = gateway.get(gateway.url_for(str(refs / "nc4_shuffle_zlib.json")) + "/.zmetadata")
    assert status == 409, body


def test_unknown_codec_leaves_array_out(gateway, refs):
    status, _, body = gateway.get(url(gateway, refs / "unknown_codec.json") + "/.zmetadata")
    assert status == 200
    keys = json.loads(body)["metadata"]
    assert "tas/.zarray" not in keys
    assert {"lat/.zarray", "lon/.zarray", "time/.zarray"} <= keys.keys()


def test_cli_inspect_warns(binary, refs):
    out = subprocess.run([str(binary), "inspect", str(refs / "unknown_codec.json")],
                         capture_output=True, text=True, check=True).stdout
    assert "tas: skipped, codec blosc is not supported" in out


def test_reference_outside_served_directory(gateway, refs):
    store = url(gateway, refs / "outside.json")
    status, _, body = gateway.get(store + "/tas/0.0.0")
    assert status == 403, body
    assert b"outside the served directories" in body
    status, _, _ = gateway.get(store + "/tas/1.0.0")
    assert status == 200


@pytest.fixture(scope="module")
def public_gateway(refs):
    proc, base = _start(gateway_binary(), [refs.parent],
                        ["--token", TOKEN, "--public", str(refs / "public")])
    yield base
    proc.terminate()
    proc.wait(timeout=10)


def test_public_references_stay_public(public_gateway, refs, gateway):
    public = refs / "public"
    base = f"{public_gateway}/z/-/python"
    # References from the public directory to its own files: readable without token.
    status, _, body = gateway.get(f"{base}{urllib.parse.quote(str(public / 'own.json'))}.zarr/tas/0.0.0")
    assert status == 200, body
    # ... to a private file: refused, with or without token.
    for token in ("-", TOKEN):
        status, _, body = gateway.get(
            f"{public_gateway}/z/{token}/python"
            f"{urllib.parse.quote(str(public / 'private.json'))}.zarr/tas/0.0.0")
        assert status == 403, body
    # The same references outside the public directory may read private files.
    status, _, _ = gateway.get(url(gateway, refs / "nc4_shuffle_zlib.json") + "/tas/0.0.0")
    assert status == 200


def test_identical_values_through_reference_and_file(gateway, refs, fixture_dir):
    """The references serve what the file itself serves."""
    via_refs = served(url(gateway, refs / "nc4_shuffle_zlib.json"))
    via_file = served(gateway.url("nc4_shuffle_zlib.nc"))
    np.testing.assert_array_equal(via_refs.tas.values, via_file.tas.values)
