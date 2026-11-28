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
