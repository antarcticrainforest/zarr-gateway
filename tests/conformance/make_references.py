"""Write kerchunk references for some of the test files.

    python make_references.py FIXTURE_DIR

Creates FIXTURE_DIR/refs/ with JSON references, Parquet references (several
record files per array), GRIB references, and a few made to fail: an
unsupported codec, a file outside the served directory, and a public
directory referring to a private file.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import warnings
from pathlib import Path

warnings.simplefilter("ignore")

from kerchunk.df import refs_to_dataframe  # noqa: E402
from kerchunk.hdf import SingleHdf5ToZarr  # noqa: E402
from kerchunk.netCDF3 import NetCDF3ToZarr  # noqa: E402

NETCDF4 = [
    "nc4_shuffle_zlib.nc",
    "nc4_contiguous.nc",
    "nc4_big_endian.nc",
    "nc4_partial_edges.nc",
    "nc4_data_first.nc",
]
NETCDF3 = ["nc3_classic.nc", "nc3_64bit.nc"]


def write(path: Path, refs: dict) -> None:
    path.write_text(json.dumps(refs))


def expand_templates(refs: dict) -> dict:
    """Parquet references have no templates: put them into the URLs."""
    refs = copy.deepcopy(refs)
    for key, value in refs["refs"].items():
        if isinstance(value, list):
            for name, url in refs.get("templates", {}).items():
                value[0] = value[0].replace("{{" + name + "}}", url)
    refs.pop("templates", None)
    return refs


def main(fixtures: Path) -> None:
    out = fixtures / "refs"
    out.mkdir(exist_ok=True)

    for name in NETCDF4:
        stem = Path(name).stem
        # Nothing inlined: every chunk is a byte range of the file.
        refs = SingleHdf5ToZarr(str(fixtures / name), inline_threshold=0).translate()
        write(out / f"{stem}.json", refs)
        refs_to_dataframe(refs, str(out / f"{stem}.parq"), record_size=2)
    # Small arrays inlined into the references, base64 or plain text.
    refs = SingleHdf5ToZarr(str(fixtures / "nc4_shuffle_zlib.nc"), inline_threshold=4096).translate()
    write(out / "inline.json", refs)
    refs_to_dataframe(refs, str(out / "inline.parq"), record_size=3)

    for name in NETCDF3:
        refs = NetCDF3ToZarr(str(fixtures / name), inline_threshold=0).translate()
        write(out / f"{Path(name).stem}.json", refs)

    try:
        from kerchunk.grib2 import scan_grib
    except ImportError:
        scan_grib = None
    if scan_grib is not None:
        # One message per reference set; URLs use the {{u}} template.
        grib = scan_grib(str(fixtures / "grib_regular.grib2"))[0]
        write(out / "grib.json", grib)
        refs_to_dataframe(expand_templates(grib), str(out / "grib.parq"), record_size=10)
        # gribscan's codec for the same message.
        raw = copy.deepcopy(grib)
        name = next(k.split("/")[0] for k, v in raw["refs"].items()
                    if k.endswith("/.zarray") and "grib" in v)
        meta = json.loads(raw["refs"][f"{name}/.zarray"])
        meta["filters"] = None
        meta["compressor"] = {"id": "gribscan.rawgrib"}
        raw["refs"][f"{name}/.zarray"] = json.dumps(meta)
        write(out / "gribscan.json", raw)

    # A codec the gateway does not know: tas is left out, the rest served.
    refs = json.loads((out / "nc4_shuffle_zlib.json").read_text())
    meta = json.loads(refs["refs"]["tas/.zarray"])
    meta["compressor"] = {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1}
    meta["filters"] = None
    refs["refs"]["tas/.zarray"] = json.dumps(meta)
    write(out / "unknown_codec.json", refs)

    # A chunk of tas pointing at a file outside the served directory.
    refs = json.loads((out / "nc4_shuffle_zlib.json").read_text())
    refs["refs"]["tas/0.0.0"] = ["/etc/hostname", 0, 4]
    write(out / "outside.json", refs)

    # Public directory: references to a public copy work, references back
    # into the private fixtures do not.
    public = out / "public"
    public.mkdir(exist_ok=True)
    shutil.copy(fixtures / "nc4_shuffle_zlib.nc", public / "data.nc")
    write(public / "own.json",
          SingleHdf5ToZarr(str(public / "data.nc"), inline_threshold=0).translate())
    write(public / "private.json",
          SingleHdf5ToZarr(str(fixtures / "nc4_shuffle_zlib.nc"), inline_threshold=0).translate())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
