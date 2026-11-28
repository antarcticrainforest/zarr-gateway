"""Create the files used by bench/replay.py.

- small.nc:     4 x 180 x 360 float32, contiguous (what xarray writes by default)
- small.grib2:  the same field as 4 GRIB2 messages, CCSDS, 16 bits
- large.grib2:  2 messages on a 0.1 degree grid (3600 x 1801, 6.5M points), CCSDS

Usage: python make_bench_data.py OUTDIR
"""

import sys
from pathlib import Path

import numpy as np


def small_nc(path: Path) -> None:
    import netCDF4

    rng = np.random.default_rng(1)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 4)
        ds.createDimension("lat", 180)
        ds.createDimension("lon", 360)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 1979-01-16"
        t[:] = [0, 30, 59, 90]
        lat = ds.createVariable("lat", "f8", ("lat",))
        lat[:] = np.arange(-89.5, 90, 1.0)
        lon = ds.createVariable("lon", "f8", ("lon",))
        lon[:] = np.arange(0.5, 360, 1.0)
        v = ds.createVariable("iicethic", "f4", ("time", "lat", "lon"), fill_value=np.float32(1e20))
        v[:] = rng.random((4, 180, 360)).astype("f4")


def grib(path: Path, ni: int, nj: int, steps, inc: float) -> None:
    import eccodes

    rng = np.random.default_rng(2)
    with open(path, "wb") as f:
        for step in steps:
            gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
            for k, v in dict(
                Ni=ni, Nj=nj,
                latitudeOfFirstGridPointInDegrees=90.0 - inc / 2 if nj % 2 == 0 else 90.0,
                longitudeOfFirstGridPointInDegrees=0.0,
                latitudeOfLastGridPointInDegrees=-(90.0 - inc / 2) if nj % 2 == 0 else -90.0,
                longitudeOfLastGridPointInDegrees=360.0 - inc,
                iDirectionIncrementInDegrees=inc, jDirectionIncrementInDegrees=inc,
                discipline=10, parameterCategory=2, parameterNumber=1,
                dataDate=20210101, dataTime=0, forecastTime=step,
                packingType="grid_ccsds", bitsPerValue=16,
            ).items():
                eccodes.codes_set(gid, k, v)
            # A smooth field with a little noise, like real geophysical data
            # (pure noise is the worst case for compression).
            lat = np.linspace(-np.pi / 2, np.pi / 2, nj)[:, None]
            lon = np.linspace(0, 2 * np.pi, ni)[None, :]
            field = 1.5 + np.cos(lat) * np.sin(3 * lon + step / 100.0) + 0.01 * rng.standard_normal((nj, ni))
            eccodes.codes_set_values(gid, field.ravel().astype("f8"))
            f.write(eccodes.codes_get_message(gid))
            eccodes.codes_release(gid)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "bench-data")
    out.mkdir(parents=True, exist_ok=True)
    small_nc(out / "small.nc")
    grib(out / "small.grib2", 360, 180, (0, 744, 1416, 2160), 1.0)
    grib(out / "large.grib2", 3600, 1801, (0, 24), 0.1)
    print(f"wrote bench files to {out}")
