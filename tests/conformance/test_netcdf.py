"""netCDF3, netCDF4 and plain HDF5 files read through the gateway must give
exactly what reading the file directly gives."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import xarray as xr

NETCDF = [
    "nc4_shuffle_zlib.nc",
    "nc4_partial_edges.nc",
    "nc4_contiguous.nc",
    "nc4_data_first.nc",
    "nc4_unallocated.nc",
    "nc4_big_endian.nc",
    "nc4_fletcher32.nc",
    "nc3_classic.nc",
    "nc3_64bit.nc",
    "nc3_single_record.nc",
    "nc3_cdf5.nc",
    "nc3_large.nc",
]
PLAIN_HDF5 = ["h5_plain.h5"]
PROFILES = ["python", "browser"]
RAW = dict(decode_cf=False, mask_and_scale=False, decode_times=False)


def open_zarr(url: str, **kwargs) -> xr.Dataset:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return xr.open_zarr(url, consolidated=True, zarr_format=2, **kwargs)


def open_direct(path, **kwargs) -> xr.Dataset:
    return xr.open_dataset(path, engine="netcdf4", **kwargs)


def same_values(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", NETCDF + PLAIN_HDF5)
def test_raw_values_identical(gateway, fixture_dir, name, profile):
    """Undecoded values, including fill values and unwritten chunks, are
    bit-for-bit identical."""
    direct = open_direct(fixture_dir / name, **RAW)
    served = open_zarr(gateway.url(name, profile), **RAW)
    assert set(direct.variables) == set(served.variables)
    for var in direct.variables:
        a, b = direct[var].values, served[var].values
        assert a.dtype == b.dtype or (a.dtype.kind == b.dtype.kind and a.itemsize == b.itemsize), var
        assert same_values(a, b), f"{name}:{var} differs ({profile})"


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", NETCDF)
def test_dimensions_identical(gateway, fixture_dir, name, profile):
    direct = open_direct(fixture_dir / name, **RAW)
    served = open_zarr(gateway.url(name, profile), **RAW)
    for var in direct.variables:
        assert direct[var].dims == served[var].dims, var
    assert dict(direct.sizes) == dict(served.sizes)


@pytest.mark.parametrize("name", NETCDF)
def test_decoded_values_match(gateway, fixture_dir, name):
    """After CF decoding (masking, scale/offset, times) both agree. The
    decoded dtype may differ: JSON attributes carry no float width."""
    direct = open_direct(fixture_dir / name)
    served = open_zarr(gateway.url(name, "browser"))
    for var in direct.variables:
        a, b = direct[var].values, served[var].values
        assert a.shape == b.shape, var
        if a.dtype.kind in "fc":
            np.testing.assert_allclose(b, a, rtol=1e-6, equal_nan=True, err_msg=var)
        else:
            np.testing.assert_array_equal(b, a, err_msg=var)


def _normalise(value):
    arr = np.asarray(value)
    if arr.dtype.kind in "iuf":
        return arr.astype("f8").ravel().tolist()
    return value


@pytest.mark.parametrize("name", NETCDF)
def test_attributes_preserved(gateway, fixture_dir, name):
    direct = open_direct(fixture_dir / name, **RAW)
    served = open_zarr(gateway.url(name, "python"), **RAW)
    skip = {"_FillValue", "coordinates"}
    for key, value in direct.attrs.items():
        assert _normalise(served.attrs[key]) == _normalise(value), key
    for var in direct.variables:
        for key, value in direct[var].attrs.items():
            if key in skip:
                continue
            assert key in served[var].attrs, f"{var}.{key} missing"
            assert _normalise(served[var].attrs[key]) == _normalise(value), f"{var}.{key}"


def test_fill_value_advertised(gateway, fixture_dir):
    served = open_zarr(gateway.url("nc4_shuffle_zlib.nc", "browser"))
    assert served["tas"].encoding["_FillValue"] == pytest.approx(-999.0)
    # The masked block comes back as NaN after decoding.
    assert np.isnan(served["tas"].values[1, 10:20, 30:40]).all()


def test_contiguous_data_is_split_into_chunks(gateway, fixture_dir):
    status, _, body = gateway.get(gateway.url("nc4_contiguous.nc") + "/big/.zarray")
    assert status == 200
    import json

    zarray = json.loads(body)
    assert zarray["chunks"][0] < zarray["shape"][0]
    # Stored uncompressed: compressed on the way out by default.
    assert zarray["compressor"]["id"] == "lz4"
