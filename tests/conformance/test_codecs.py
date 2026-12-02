"""The python profile's re-encoding codec: every choice decodes to the same data."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

from conftest import TOKEN, Gateway, _start, gateway_binary


@pytest.fixture(scope="module")
def by_codec(fixture_dir):
    started = {}
    for codec in ("zlib", "lz4", "zstd"):
        proc, url = _start(gateway_binary(), [fixture_dir],
                           ["--token", TOKEN, "--python-codec", codec])
        started[codec] = (proc, Gateway(url, fixture_dir))
    yield {codec: gw for codec, (_, gw) in started.items()}
    for proc, _ in started.values():
        proc.terminate()
        proc.wait(timeout=10)


@pytest.mark.parametrize("name, var", [("grib_multi.grib2", "t"), ("nc4_fletcher32.nc", None)])
def test_codecs_decode_to_the_same_data(by_codec, name, var):
    ids = {"zlib": "zlib", "lz4": "lz4", "zstd": "zstd"}
    results = {}
    for codec, gw in by_codec.items():
        url = gw.url(name, "python")
        meta = json.loads(gw.get(url + "/.zmetadata")[2])["metadata"]
        var_name = var or next(k.split("/")[0] for k, v in meta.items()
                               if k.endswith("/.zarray") and len(v["shape"]) > 1)
        zarray = meta[f"{var_name}/.zarray"]
        # These arrays cannot be passed through, so the chosen codec is used.
        assert zarray["compressor"]["id"] == ids[codec], zarray
        ds = xr.open_zarr(url, consolidated=True, zarr_format=2)
        results[codec] = ds[var_name].values
    np.testing.assert_array_equal(results["lz4"], results["zlib"])
    np.testing.assert_array_equal(results["zstd"], results["zlib"])


def test_browser_profile_stays_zlib(by_codec):
    gw = by_codec["zstd"]
    meta = json.loads(gw.get(gw.url("grib_multi.grib2", "browser") + "/.zmetadata")[2])["metadata"]
    assert meta["t/.zarray"]["compressor"]["id"] == "zlib"
    assert meta["t/.zarray"]["filters"] is None


@pytest.fixture(scope="module")
def raw_pass_through(fixture_dir):
    proc, url = _start(gateway_binary(), [fixture_dir],
                       ["--token", TOKEN, "--python-raw", "pass-through"])
    yield Gateway(url, fixture_dir)
    proc.terminate()
    proc.wait(timeout=10)


@pytest.mark.parametrize("name", ["nc3_classic.nc", "nc4_contiguous.nc"])
def test_raw_data_compressed_or_passed_through(by_codec, raw_pass_through, name):
    compressed, raw = by_codec["lz4"], raw_pass_through
    meta_c = json.loads(compressed.get(compressed.url(name) + "/.zmetadata")[2])["metadata"]
    meta_r = json.loads(raw.get(raw.url(name) + "/.zmetadata")[2])["metadata"]
    arrays = [k for k, v in meta_r.items() if k.endswith("/.zarray") and v["compressor"] is None]
    assert arrays, "fixture has no uncompressed arrays"
    for key in arrays:
        assert meta_c[key]["compressor"]["id"] == "lz4"
        # Byte order is kept either way (netCDF3 is big-endian).
        assert meta_c[key]["dtype"] == meta_r[key]["dtype"]
    a = xr.open_zarr(compressed.url(name), consolidated=True, zarr_format=2).load()
    b = xr.open_zarr(raw.url(name), consolidated=True, zarr_format=2).load()
    xr.testing.assert_identical(a, b)


@pytest.fixture(scope="module")
def reencoding(fixture_dir):
    proc, url = _start(gateway_binary(), [fixture_dir],
                       ["--token", TOKEN, "--python-native", "reencode"])
    yield Gateway(url, fixture_dir)
    proc.terminate()
    proc.wait(timeout=10)


def test_reencoding_stored_zlib(by_codec, reencoding):
    name, var = "nc4_shuffle_zlib.nc", "tas"
    stored, reencoded = by_codec["lz4"], reencoding
    zarray = lambda gw: json.loads(gw.get(gw.url(name) + f"/{var}/.zarray")[2])
    # Default: the stored shuffle + zlib chunks pass through untouched.
    assert zarray(stored)["compressor"]["id"] == "zlib"
    # reencode: the same data, as shuffle + LZ4.
    assert zarray(reencoded)["compressor"]["id"] == "lz4"
    a = xr.open_zarr(stored.url(name), consolidated=True, zarr_format=2).load()
    b = xr.open_zarr(reencoded.url(name), consolidated=True, zarr_format=2).load()
    xr.testing.assert_identical(a, b)
