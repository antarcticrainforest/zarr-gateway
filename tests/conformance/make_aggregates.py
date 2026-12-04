"""Files to join, for test_aggregates.py: make_aggregates.py OUT_DIR.

era5/   one directory per variable, contiguous netCDF4, 2025 has 11 months;
        the first directory holds a 2D variable, a later one has `plev`
zlib/   compressed, 12 months per chunk (11 in 2025), each year in its own
        time units, with time bounds
gap/    zmla misses June 2024, which tas has
cmor/   one directory per variable, time bounds in every file, as CMOR
        writes them (the same bounds in both directories)
levels/ the scalar coordinate height: 2 m for hurs and tas, 10 m for sfcWind
gridmap/ clivi and lai on a rotated grid, as CMOR writes it: a char
        rotated_pole whose value differs (unset, "x"), same attributes
gridpole/ the same, but lai's pole is elsewhere: a different grid
public/ two years under the public prefix
"""

import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

out = sys.argv[1]
rng = np.random.default_rng(7)
GRID = {"plev": 3, "lat": 16, "lon": 32}



def rotate(path, var, value, pole_latitude):
    """Put `var` on a rotated grid as CMOR does: a char `rotated_pole` whose
    attributes define the grid; `value` None leaves it unset."""
    import netCDF4
    with netCDF4.Dataset(path, "a") as nc:
        pole = nc.createVariable("rotated_pole", "S1")
        pole.grid_mapping_name = "rotated_latitude_longitude"
        pole.grid_north_pole_latitude = pole_latitude
        pole.grid_north_pole_longitude = -162.0
        pole.long_name = "coordinates of the rotated North Pole"
        if value is not None:
            pole[...] = np.array(value, dtype="S1")
        nc[var].grid_mapping = "rotated_pole"

def write(path, var, dims, year, months, encoding=None, units=None, bounds=False, height=None):
    t = pd.DatetimeIndex([f"{year}-{m:02d}-01" for m in months])
    shape = [len(t) if d == "time" else GRID[d] for d in dims]
    coords = {"time": t, "lat": np.linspace(-80, 80, GRID["lat"]), "lon": np.linspace(0, 350, GRID["lon"])}
    if "plev" in dims:
        coords["plev"] = [100000.0, 50000.0, 25000.0]
    ds = xr.Dataset({var: (dims, rng.random(shape).astype("f4"), {"units": "K", "comment": f"from {year}"})},
                    coords=coords, attrs={"history": f"made {year}", "source": "test"})
    if height is not None:
        ds = ds.assign_coords(height=xr.DataArray(height, attrs={"units": "m", "standard_name": "height"}))
    enc = {"time": {"units": units or "hours since 1900-01-01", "dtype": "f8"}}
    if bounds:
        ds["time"].attrs["bounds"] = "time_bnds"
        ds["time_bnds"] = (("time", "bnds"), np.stack([t.values, (t + pd.offsets.MonthBegin(1)).values], 1))
        enc["time_bnds"] = {"units": enc["time"]["units"]}
    if encoding:
        enc[var] = encoding(dims, len(t))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds.to_netcdf(path, encoding=enc)


def chunked(size):
    return lambda dims, n: {"zlib": True, "shuffle": True,
                            "chunksizes": tuple(min(size, n) if d == "time" else GRID[d] for d in dims)}


full, eleven = list(range(1, 13)), list(range(1, 12))
for year in (2023, 2024, 2025):
    months = eleven if year == 2025 else full
    for var, dims in (("a_tas", ("time", "lat", "lon")), ("b_ta", ("time", "plev", "lat", "lon")),
                      ("zmla", ("time", "lat", "lon"))):
        write(f"{out}/era5/{var}/{var}_{year}.nc", var, dims, year, months)
    write(f"{out}/zlib/tas_{year}.nc", "tas", ("time", "lat", "lon"), year, months, chunked(12),
          units=f"days since {year}-01-01", bounds=True)
    write(f"{out}/gap/tas/tas_{year}.nc", "tas", ("time", "lat", "lon"), year, months)
    write(f"{out}/gap/zmla/zmla_{year}.nc", "zmla", ("time", "lat", "lon"), year,
          [m for m in months if not (year == 2024 and m == 6)])
    for var in ("pr", "tas"):
        write(f"{out}/cmor/{var}/{var}_{year}.nc", var, ("time", "lat", "lon"), year, months,
              units="days since 1949-12-01", bounds=True)
    for layout, var, value, pole in (("gridmap", "clivi", None, 39.25), ("gridmap", "lai", b"x", 39.25),
                                     ("gridpole", "clivi", None, 39.25), ("gridpole", "lai", None, 40.0)):
        path = f"{out}/{layout}/{var}/{var}_{year}.nc"
        write(path, var, ("time", "lat", "lon"), year, months, units="days since 1949-12-01")
        rotate(path, var, value, pole)
    for var, height in (("hurs", 2.0), ("sfcWind", 10.0), ("tas", 2.0)):
        write(f"{out}/levels/{var}/{var}_{year}.nc", var, ("time", "lat", "lon"), year, months,
              units="days since 1949-12-01", bounds=True, height=height)
for year in (2023, 2024):
    write(f"{out}/public/tas_{year}.nc", "tas", ("time", "lat", "lon"), year, full, chunked(1))
