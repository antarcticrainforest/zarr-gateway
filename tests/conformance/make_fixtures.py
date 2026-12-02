"""Generate the files the conformance suite serves through zarr-gateway.

Each fixture exercises one storage feature: compression filters, edge
chunks, unallocated chunks, contiguous and compact layouts, byte order,
netCDF3 record variables, and the GRIB2 packings and grids we support.

Usage: python make_fixtures.py OUTDIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover
    netCDF4 = None

try:
    import eccodes
except ImportError:  # pragma: no cover
    eccodes = None

RNG = np.random.default_rng(42)


def _coords(ds, nlat, nlon, ntime=None, unlimited=False):
    if ntime is not None:
        ds.createDimension("time", None if unlimited else ntime)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2000-01-01 00:00:00"
        t.calendar = "standard"
        t.standard_name = "time"
        if not unlimited:
            t[:] = np.arange(ntime) * 30.5
    ds.createDimension("lat", nlat)
    ds.createDimension("lon", nlon)
    lat = ds.createVariable("lat", "f8", ("lat",))
    lat.units = "degrees_north"
    lat.standard_name = "latitude"
    lat[:] = np.linspace(-89.0, 89.0, nlat)
    lon = ds.createVariable("lon", "f8", ("lon",))
    lon.units = "degrees_east"
    lon.standard_name = "longitude"
    lon[:] = np.linspace(0.0, 358.0, nlon)


def nc4_shuffle_zlib(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.title = "shuffle + zlib, one chunk per time step"
        ds.institution = "zarr-gateway tests"
        ds.int_attr = np.int32(7)
        ds.float_list = np.array([1.5, 2.5, -3.25])
        _coords(ds, 90, 180, ntime=4)
        v = ds.createVariable(
            "tas", "f4", ("time", "lat", "lon"), zlib=True, complevel=4, shuffle=True,
            chunksizes=(1, 90, 180), fill_value=np.float32(-999.0),
        )
        v.units = "K"
        v.long_name = "near-surface air temperature"
        v.cell_methods = "time: mean"
        data = (280 + 15 * RNG.standard_normal((4, 90, 180))).astype("f4")
        data[1, 10:20, 30:40] = -999.0  # masked block
        v[:] = data


def nc4_partial_edges(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        _coords(ds, 37, 73, ntime=5)
        v = ds.createVariable(
            "pr", "f8", ("time", "lat", "lon"), zlib=True, complevel=2, shuffle=False,
            chunksizes=(2, 16, 32),
        )
        v.units = "kg m-2 s-1"
        v[:] = RNG.random((5, 37, 73))
        p = ds.createVariable(
            "packed", "i2", ("time", "lat", "lon"), zlib=True, chunksizes=(1, 37, 73),
            fill_value=np.int16(-32767),
        )
        p.scale_factor = np.float32(0.01)
        p.add_offset = np.float32(273.15)
        p.units = "K"
        values = (RNG.random((5, 37, 73)) * 600 - 300).round().astype("i2")
        values[0, 0, :5] = -32767
        p.set_auto_maskandscale(False)
        p[:] = values
        u = ds.createVariable("mask", "u1", ("lat", "lon"), zlib=True, chunksizes=(10, 73))
        u[:] = (RNG.random((37, 73)) > 0.5).astype("u1")


def nc4_contiguous(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        _coords(ds, 400, 500, ntime=10)
        # 10 x 400 x 500 float32 = 8 MB: the gateway splits it into several chunks.
        v = ds.createVariable("big", "f4", ("time", "lat", "lon"), contiguous=True)
        v[:] = RNG.standard_normal((10, 400, 500)).astype("f4")
        s = ds.createVariable("crs", "i4", ())
        s.grid_mapping_name = "latitude_longitude"
        s[...] = 0
        ds.createDimension("station", 3)
        ds.createDimension("strlen", 8)
        c = ds.createVariable("station_name", "S1", ("station", "strlen"))
        c[:] = netCDF4.stringtochar(np.array(["alpha", "bravo", "charlie"], dtype="S8"))


def nc4_data_first(path: Path) -> None:
    """The data variable defined before its coordinates, as xarray writes
    files. netCDF-C 4.10 then gives the data variable a _Netcdf4Dimid too."""
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", 4)
        ds.createDimension("lat", 18)
        ds.createDimension("lon", 36)
        v = ds.createVariable("tas", "f4", ("time", "lat", "lon"), zlib=True)
        v.units = "K"
        v[:] = (280 + RNG.standard_normal((4, 18, 36))).astype("f4")
        t = ds.createVariable("time", "i8", ("time",))
        t.units = "days since 2026-01-01 00:00:00"
        t[:] = np.arange(4)
        lat = ds.createVariable("lat", "f8", ("lat",))
        lat[:] = np.linspace(-85.0, 85.0, 18)
        lon = ds.createVariable("lon", "f8", ("lon",))
        lon[:] = np.linspace(0.0, 350.0, 36)


def h5_plain(path: Path) -> None:
    """A plain HDF5 file (not written by netCDF): no dimension scales, a
    compact dataset and a chunked one."""
    import h5py

    with h5py.File(path, "w") as f:
        f.attrs["source"] = "h5py"
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.COMPACT)
        space = h5py.h5s.create_simple((4,))
        dsid = h5py.h5d.create(f.id, b"compact", h5py.h5t.IEEE_F64LE, space, dcpl=dcpl)
        dsid.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([1.0, 2.0, 3.0, 4.0]))
        d = f.create_dataset(
            "chunked", data=RNG.standard_normal((6, 50)).astype("f4"), chunks=(4, 25),
            compression="gzip", compression_opts=3, shuffle=True,
        )
        d.attrs["units"] = "m"


def nc4_unallocated(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        _coords(ds, 20, 30, ntime=6, unlimited=True)
        ds.variables["time"][:] = np.arange(6)
        with_fill = ds.createVariable(
            "with_fill", "f4", ("time", "lat", "lon"), zlib=True, chunksizes=(1, 10, 10),
            fill_value=np.float32(1e20),
        )
        with_fill[0] = np.ones((20, 30), "f4")
        with_fill[3, :10, :10] = 2.0
        default_fill = ds.createVariable(
            "default_fill", "f4", ("time", "lat", "lon"), zlib=True, chunksizes=(2, 20, 30),
        )
        default_fill[0:2] = np.full((2, 20, 30), 5.0, "f4")


def nc4_big_endian(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        _coords(ds, 30, 60, ntime=3)
        v = ds.createVariable(
            "be", "f8", ("time", "lat", "lon"), endian="big", zlib=True, shuffle=True,
            chunksizes=(1, 30, 60),
        )
        v[:] = RNG.standard_normal((3, 30, 60))
        i = ds.createVariable("be_int", "i4", ("lat", "lon"), endian="big", contiguous=True)
        i[:] = np.arange(30 * 60).reshape(30, 60)


def nc4_fletcher32(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        _coords(ds, 30, 40, ntime=2)
        v = ds.createVariable(
            "checked", "f4", ("time", "lat", "lon"), zlib=True, shuffle=True,
            fletcher32=True, chunksizes=(1, 15, 40),
        )
        v[:] = RNG.standard_normal((2, 30, 40)).astype("f4")


def nc3_classic(path: Path, fmt: str = "NETCDF3_CLASSIC") -> None:
    with netCDF4.Dataset(path, "w", format=fmt) as ds:
        ds.title = f"netCDF3 test ({fmt})"
        ds.history = "created by make_fixtures.py"
        _coords(ds, 45, 90, ntime=5, unlimited=True)
        ds.variables["time"][:] = np.arange(5) * 1.0
        t = ds.createVariable("temp", "f4", ("time", "lat", "lon"), fill_value=np.float32(-1e30))
        t.units = "K"
        data = (250 + 50 * RNG.random((5, 45, 90))).astype("f4")
        data[2, 0, 0] = -1e30
        t[:] = data
        n = ds.createVariable("count", "i2", ("time",))
        n[:] = np.array([1, 2, 3, 4, 5], "i2")
        b = ds.createVariable("flag", "i1", ("lat",))
        b[:] = np.arange(45, dtype="i1")
        ds.createDimension("strlen", 6)
        c = ds.createVariable("label", "S1", ("time", "strlen"))
        c[:] = netCDF4.stringtochar(np.array(["a", "bb", "ccc", "dddd", "eeeee"], dtype="S6"))
        big = ds.createVariable("big", "f8", ("lat", "lon"))
        big[:] = RNG.random((45, 90))


def nc3_64bit(path: Path) -> None:
    nc3_classic(path, "NETCDF3_64BIT_OFFSET")


def nc3_single_record(path: Path) -> None:
    # One record variable of a 2-byte type with an odd length: records are
    # not padded in this case.
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("time", None)
        ds.createDimension("x", 3)
        v = ds.createVariable("s", "i2", ("time", "x"))
        v[:] = np.arange(21, dtype="i2").reshape(7, 3)


def nc3_cdf5(path: Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as ds:
        ds.createDimension("n", 10)
        ds.createDimension("rec", None)
        a = ds.createVariable("u4", "u4", ("n",))
        a[:] = np.arange(10, dtype="u4") * 1000
        b = ds.createVariable("i8", "i8", ("rec", "n"))
        b[:] = np.arange(30, dtype="i8").reshape(3, 10) - 15
        c = ds.createVariable("u2", "u2", ("rec",))
        c[:] = [1, 2, 3]


def nc3_large(path: Path) -> None:
    # 8 x 300 x 400 float64 = 7.7 MB, split into several made-up chunks.
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("z", 8)
        ds.createDimension("y", 300)
        ds.createDimension("x", 400)
        v = ds.createVariable("field", "f8", ("z", "y", "x"))
        v[:] = RNG.standard_normal((8, 300, 400))


# --- GRIB2 -------------------------------------------------------------------


def _grib_message(sample: str, values: np.ndarray, **keys) -> bytes:
    gid = eccodes.codes_grib_new_from_samples(sample)
    try:
        for k, v in keys.items():
            if isinstance(v, str):
                eccodes.codes_set_string(gid, k, v)
            else:
                eccodes.codes_set(gid, k, v)
        if np.isnan(values).any():
            eccodes.codes_set(gid, "bitmapPresent", 1)
            eccodes.codes_set(gid, "missingValue", 9999.0)
            values = np.where(np.isnan(values), 9999.0, values)
        eccodes.codes_set_values(gid, values.astype("f8").ravel())
        return eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)


def _regular_keys(ni=90, nj=45):
    return dict(
        Ni=ni, Nj=nj,
        latitudeOfFirstGridPointInDegrees=88.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        latitudeOfLastGridPointInDegrees=-88.0,
        longitudeOfLastGridPointInDegrees=356.0,
        iDirectionIncrementInDegrees=4.0,
        jDirectionIncrementInDegrees=4.0,
    )


def grib_regular(path: Path, packing: str = "grid_simple") -> None:
    keys = _regular_keys()
    with open(path, "wb") as f:
        for step in (0, 6, 12, 18):
            values = 270 + 30 * RNG.random((45, 90))
            f.write(_grib_message(
                "regular_ll_sfc_grib2", values,
                **keys, discipline=0, parameterCategory=0, parameterNumber=0,
                typeOfFirstFixedSurface=103, scaleFactorOfFirstFixedSurface=0,
                scaledValueOfFirstFixedSurface=2, dataDate=20210101, dataTime=0,
                indicatorOfUnitOfTimeRange=1, forecastTime=step,
                packingType=packing, bitsPerValue=16,
            ))


def grib_ccsds(path: Path) -> None:
    grib_regular(path, packing="grid_ccsds")


def grib_multi(path: Path) -> None:
    keys = _regular_keys(ni=36, nj=18)
    keys.update(
        latitudeOfFirstGridPointInDegrees=85.0, latitudeOfLastGridPointInDegrees=-85.0,
        longitudeOfLastGridPointInDegrees=350.0,
        iDirectionIncrementInDegrees=10.0, jDirectionIncrementInDegrees=10.0,
    )
    with open(path, "wb") as f:
        for time in (0, 1200):
            for number, base in ((0, 250.0), (2, 0.0)):  # temperature, u-wind
                for level in (500, 850, 1000):
                    values = base + 20 * RNG.random((18, 36))
                    f.write(_grib_message(
                        "regular_ll_pl_grib2", values,
                        **keys, discipline=0, parameterCategory=2 if number else 0,
                        parameterNumber=number, typeOfFirstFixedSurface=100,
                        scaleFactorOfFirstFixedSurface=0,
                        scaledValueOfFirstFixedSurface=level * 100,
                        dataDate=20210601, dataTime=time, forecastTime=0,
                        packingType="grid_simple", bitsPerValue=12,
                    ))


def grib_reduced_gg(path: Path) -> None:
    with open(path, "wb") as f:
        for step in (0, 24):
            gid = eccodes.codes_grib_new_from_samples("reduced_gg_pl_32_grib2")
            n = eccodes.codes_get(gid, "numberOfValues")
            eccodes.codes_release(gid)
            values = 1000 + 50 * RNG.random(n)
            f.write(_grib_message(
                "reduced_gg_pl_32_grib2", values,
                discipline=0, parameterCategory=3, parameterNumber=1,
                typeOfFirstFixedSurface=101, dataDate=20200301, dataTime=0,
                forecastTime=step, packingType="grid_simple", bitsPerValue=16,
            ))


def grib_regular_gg_bitmap(path: Path) -> None:
    gid = eccodes.codes_grib_new_from_samples("regular_gg_sfc_grib2")
    nj, ni = eccodes.codes_get(gid, "Nj"), eccodes.codes_get(gid, "Ni")
    eccodes.codes_release(gid)
    values = 280 + 10 * RNG.random((nj, ni))
    values[:5, :] = np.nan  # polar cap missing: needs a bitmap
    values[20, 10:20] = np.nan
    with open(path, "wb") as f:
        f.write(_grib_message(
            "regular_gg_sfc_grib2", values,
            discipline=10, parameterCategory=2, parameterNumber=1,
            typeOfFirstFixedSurface=1, dataDate=20210101, dataTime=0, forecastTime=0,
            packingType="grid_simple", bitsPerValue=16,
        ))


FIXTURES = {
    "nc4_shuffle_zlib.nc": nc4_shuffle_zlib,
    "nc4_partial_edges.nc": nc4_partial_edges,
    "nc4_contiguous.nc": nc4_contiguous,
    "nc4_data_first.nc": nc4_data_first,
    "nc4_unallocated.nc": nc4_unallocated,
    "nc4_big_endian.nc": nc4_big_endian,
    "nc4_fletcher32.nc": nc4_fletcher32,
    "h5_plain.h5": h5_plain,
    "nc3_classic.nc": nc3_classic,
    "nc3_64bit.nc": nc3_64bit,
    "nc3_single_record.nc": nc3_single_record,
    "nc3_cdf5.nc": nc3_cdf5,
    "nc3_large.nc": nc3_large,
    "grib_regular.grib2": grib_regular,
    "grib_ccsds.grib2": grib_ccsds,
    "grib_multi.grib2": grib_multi,
    "grib_reduced_gg.grib2": grib_reduced_gg,
    "grib_regular_gg_bitmap.grib2": grib_regular_gg_bitmap,
}


def main(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for name, make in FIXTURES.items():
        needs = eccodes if name.endswith(".grib2") else netCDF4
        if needs is None:
            print(f"skip {name}: library missing")
            continue
        make(outdir / name)
        print(f"wrote {outdir / name}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures"))
