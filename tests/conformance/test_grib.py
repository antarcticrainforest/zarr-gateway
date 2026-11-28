"""GRIB2 fields read through the gateway must match what ecCodes decodes."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pytest
import xarray as xr

eccodes = pytest.importorskip("eccodes")

GRIB = [
    "grib_regular.grib2",
    "grib_ccsds.grib2",
    "grib_multi.grib2",
    "grib_reduced_gg.grib2",
    "grib_regular_gg_bitmap.grib2",
]


def open_zarr(url: str) -> xr.Dataset:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return xr.open_zarr(url, consolidated=True, zarr_format=2)


def messages(path):
    with open(path, "rb") as f:
        while (gid := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                yield gid
            finally:
                eccodes.codes_release(gid)


def find_variable(ds: xr.Dataset, gid) -> xr.DataArray:
    key = tuple(eccodes.codes_get(gid, k) for k in
                ("discipline", "parameterCategory", "parameterNumber"))
    for name in ds.data_vars:
        a = ds[name].attrs
        if (a.get("GRIB_discipline"), a.get("GRIB_parameterCategory"),
                a.get("GRIB_parameterNumber")) == key:
            return ds[name]
    raise AssertionError(f"no variable for parameter {key}")


def valid_time(gid) -> np.datetime64:
    date = eccodes.codes_get(gid, "validityDate")
    time = eccodes.codes_get(gid, "validityTime")
    return np.datetime64(dt.datetime.strptime(f"{date}{time:04d}", "%Y%m%d%H%M"))


def expected_values(gid) -> np.ndarray:
    values = eccodes.codes_get_values(gid)
    if eccodes.codes_get(gid, "bitmapPresent"):
        values = np.where(values == eccodes.codes_get(gid, "missingValue"), np.nan, values)
    return values


@pytest.mark.parametrize("profile", ["python", "browser"])
@pytest.mark.parametrize("name", GRIB)
def test_values_match_eccodes(gateway, fixture_dir, name, profile):
    ds = open_zarr(gateway.url(name, profile))
    count = 0
    for gid in messages(fixture_dir / name):
        da = find_variable(ds, gid)
        sel = {}
        if "time" in da.dims:
            sel["time"] = valid_time(gid)
        if "isobaricInhPa" in da.dims:
            sel["isobaricInhPa"] = eccodes.codes_get(gid, "level")
        got = da.sel(sel).values.ravel()
        # The gateway decodes to float32, ecCodes to float64.
        np.testing.assert_allclose(got, expected_values(gid), rtol=2e-6, atol=1e-5,
                                   equal_nan=True)
        count += 1
    assert count > 0


@pytest.mark.parametrize("name", GRIB)
def test_coordinates_match_eccodes(gateway, fixture_dir, name):
    ds = open_zarr(gateway.url(name, "browser"))
    # Read inside the loop: the handle is released when the generator closes.
    for gid in messages(fixture_dir / name):
        if eccodes.codes_get(gid, "gridType") == "reduced_gg":
            lat = eccodes.codes_get_array(gid, "latitudes")
            lon = eccodes.codes_get_array(gid, "longitudes")
        else:
            lat = eccodes.codes_get_array(gid, "distinctLatitudes")
            lon = eccodes.codes_get_array(gid, "distinctLongitudes")
            if eccodes.codes_get(gid, "jScansPositively") == 0 and lat[0] < lat[-1]:
                lat = lat[::-1]
        break
    np.testing.assert_allclose(ds["latitude"].values, lat, atol=1e-6)
    np.testing.assert_allclose(ds["longitude"].values, lon, atol=1e-6)


def test_time_axis_and_levels(gateway):
    ds = open_zarr(gateway.url("grib_multi.grib2", "browser"))
    assert ds["t"].dims == ("time", "isobaricInhPa", "latitude", "longitude")
    assert list(ds["isobaricInhPa"].values) == [500.0, 850.0, 1000.0]
    assert list(ds["time"].values) == [np.datetime64("2021-06-01T00:00"),
                                       np.datetime64("2021-06-01T12:00")]


def test_reduced_grid_has_coordinates_on_values_dim(gateway):
    ds = open_zarr(gateway.url("grib_reduced_gg.grib2", "browser"))
    assert ds["prmsl"].dims == ("time", "values")
    assert ds["latitude"].dims == ("values",)
    assert "latitude" in ds.coords and "longitude" in ds.coords
