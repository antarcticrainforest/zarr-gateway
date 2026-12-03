#!/usr/bin/env python3
"""Combine netCDF and HDF5 files into one kerchunk reference set.

For every chunk of every variable the references record the file holding it
and its byte range. Only the file headers are read; no data is copied.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import shutil
import sys
import warnings
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, NamedTuple

PROG = "make_kerchunk"
log = logging.getLogger(PROG)

FORMATS = {".json": "json", ".parq": "parquet", ".parquet": "parquet"}
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
INSTALL = "pip install kerchunk h5py scipy cftime fastparquet"

EPILOG = """\
examples:
  %(prog)s -o tas.json /work/run1/tas_*.nc
  %(prog)s -o tas.parq -j 8 '/work/run1/**/tas_*.nc'
  %(prog)s -o run1.json --pattern '*.nc4' /work/run1
  %(prog)s -o run1.parq -j 16 --skip-errors /work/run1

Variables without a concat dimension (coordinates, bounds, cell areas) are
copied from the first file. Times are decoded per file when the concat
coordinate has CF units ("days since ..."), so files with different units
combine correctly. Files are referenced by absolute path: if they move, make
the references again.
"""


# Command line ------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "inputs", nargs="+", metavar="INPUT",
        help="netCDF or HDF5 files, directories (searched recursively for "
             "--pattern) or quoted glob patterns ('**' matches any depth)")
    p.add_argument(
        "-o", "--output", required=True, type=Path, metavar="PATH",
        help="references to write: .json, or .parq/.parquet for a Parquet directory")
    p.add_argument(
        "-f", "--format", choices=("json", "parquet"),
        help="output format (default: from the suffix of --output)")
    p.add_argument(
        "--force", action="store_true",
        help="replace --output if it exists")

    g = p.add_argument_group("combining")
    g.add_argument(
        "-d", "--concat-dim", action="append", metavar="DIM",
        help="dimension to join the files along; repeat for several (default: time)")
    g.add_argument(
        "-i", "--identical", action="append", metavar="VAR",
        help="also copy this variable from the first file instead of joining it; "
             "repeat for several (always copied: variables without a concat dimension)")
    g.add_argument(
        "--no-decode-times", dest="decode_times", action="store_false",
        help="join the stored values of the concat coordinates as they are; only "
             "right if every file uses the same time units")

    g = p.add_argument_group("scanning")
    g.add_argument(
        "--pattern", default="*.nc",
        help="file names to take from directories (default: %(default)s)")
    g.add_argument(
        "--inline-threshold", type=int, default=0, metavar="BYTES",
        help="keep chunks smaller than this inside the references (default: "
             "%(default)s, never). Inlined netCDF3 chunks are compressed with blosc, "
             "which zarr-gateway does not read")
    g.add_argument(
        "-j", "--jobs", type=int, default=1, metavar="N",
        help="files to scan in parallel (default: %(default)s)")
    g.add_argument(
        "--skip-errors", action="store_true",
        help="leave out files that cannot be read, with a warning, instead of stopping")

    g = p.add_argument_group("parquet")
    g.add_argument(
        "--record-size", type=int, default=10_000, metavar="N",
        help="references per Parquet file (default: %(default)s)")

    g = p.add_argument_group("messages")
    g.add_argument(
        "-v", "--verbose", action="store_true",
        help="report every file, show library warnings and tracebacks")
    g.add_argument(
        "-q", "--quiet", action="store_true",
        help="report errors only")

    args = p.parse_args(argv)
    if args.format is None:
        args.format = FORMATS.get(args.output.suffix.lower())
        if args.format is None:
            p.error(f"cannot tell the format of {args.output}: "
                    "use .json, .parq or .parquet, or --format")
    for name in ("jobs", "record_size"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.inline_threshold < 0:
        p.error("--inline-threshold must not be negative")
    if args.verbose and args.quiet:
        p.error("--verbose and --quiet exclude each other")
    args.concat_dim = list(dict.fromkeys(args.concat_dim or ["time"]))
    return args


class Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if record.levelno >= logging.WARNING:
            return f"{PROG}: {record.levelname.lower()}: {message}"
        return message


def setup_logging(args: argparse.Namespace) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(Formatter())
    log.addHandler(handler)
    log.setLevel(logging.ERROR if args.quiet else
                 logging.DEBUG if args.verbose else logging.INFO)


def require(*modules: str, why: str = "") -> None:
    """Import the modules or explain what to install."""
    for module in modules:
        try:
            __import__(module)
        except ImportError as e:
            missing = e.name or module
            raise Failure(f"{missing} is not installed{why}: {INSTALL}") from None


class Failure(Exception):
    """An error to report without a traceback."""


# Inputs ----------------------------------------------------------------------


def find_inputs(items: list[str], pattern: str) -> list[Path]:
    """The files named by the INPUT arguments, absolute and sorted."""
    found: dict[Path, None] = {}
    for item in items:
        path = Path(item)
        if path.is_dir():
            matches = [p for p in path.rglob(pattern) if p.is_file()]
            if not matches:
                raise Failure(f"no files matching {pattern!r} in {item}")
        elif path.is_file():
            matches = [path]
        elif glob.has_magic(item):
            matches = [Path(p) for p in glob.glob(item, recursive=True)
                       if Path(p).is_file()]
            if not matches:
                raise Failure(f"no files match {item}")
        else:
            raise Failure(f"no such file or directory: {item}")
        for match in matches:
            found[match.resolve()] = None
    return sorted(found)


def file_kind(path: Path) -> str:
    """'netcdf3' or 'hdf5' (netCDF4 included), from the file's signature."""
    with path.open("rb") as f:
        head = f.read(8)
        if head[:3] == b"CDF":
            if head[3:4] in (b"\x01", b"\x02"):
                return "netcdf3"
            raise ValueError("netCDF3 with 64-bit data (CDF-5) is not supported by kerchunk")
        # HDF5 may start after a user block of 512, 1024, 2048, ... bytes.
        offset = 0
        while len(head) == 8:
            if head == HDF5_SIGNATURE:
                return "hdf5"
            offset = 512 if offset == 0 else offset * 2
            f.seek(offset)
            head = f.read(8)
    raise ValueError("not a netCDF or HDF5 file")


def scan(path: Path, inline_threshold: int, show_warnings: bool) -> dict:
    """The references of one file. Runs in worker processes too."""
    with warnings.catch_warnings():
        if not show_warnings:
            warnings.simplefilter("ignore")
        if file_kind(path) == "netcdf3":
            from kerchunk.netCDF3 import NetCDF3ToZarr
            return NetCDF3ToZarr(str(path), inline_threshold=inline_threshold).translate()
        from kerchunk.hdf import SingleHdf5ToZarr
        return SingleHdf5ToZarr(str(path), inline_threshold=inline_threshold).translate()


def scanned(files: list[Path], args: argparse.Namespace
            ) -> Iterator[tuple[Path, dict | None, BaseException | None]]:
    """(file, references, error) for every file, in the order they finish."""
    job = (args.inline_threshold, args.verbose)
    if args.jobs == 1:
        for path in files:
            try:
                yield path, scan(path, *job), None
            except Exception as e:  # noqa: BLE001 - reported per file
                yield path, None, e
        return
    pool = ProcessPoolExecutor(min(args.jobs, len(files)))
    try:
        futures = {pool.submit(scan, path, *job): path for path in files}
        for future in as_completed(futures):
            error = future.exception()
            yield futures[future], None if error else future.result(), error
    finally:
        pool.shutdown(cancel_futures=True)


def scan_all(files: list[Path], args: argparse.Namespace) -> list[tuple[Path, dict]]:
    """Every file that could be read with its references, in the order of the files."""
    results: dict[Path, dict] = {}
    skipped = 0
    counter = sys.stderr.isatty() and log.level == logging.INFO and len(files) > 1
    for n, (path, refs, error) in enumerate(scanned(files, args), 1):
        if counter:
            print(f"\rscanned {n}/{len(files)} files", end="", file=sys.stderr, flush=True)
        if error is None:
            results[path] = refs
            log.debug("scanned %s", path)
            continue
        if counter:
            print(file=sys.stderr)
        message = f"cannot read {path}: {describe(error)}"
        if not args.skip_errors:
            raise Failure(message + " (--skip-errors leaves such files out)")
        log.warning(message)
        skipped += 1
    if counter:
        print(file=sys.stderr)
    if not results:
        raise Failure("none of the files could be read")
    if skipped:
        log.warning("left out %d of %d files", skipped, len(files))
    return [(path, results[path]) for path in files if path in results]


def describe(error: BaseException) -> str:
    return str(error) or type(error).__name__


# References ------------------------------------------------------------------


def load(value: Any) -> Any:
    return json.loads(value) if isinstance(value, (str, bytes)) else value


class Info(NamedTuple):
    dims: list[str]
    shape: list[int]
    chunks: list[int]
    attrs: dict
    meta: dict  # the .zarray


def arrays(refs: dict) -> dict[str, Info]:
    """Every top-level array of a reference set."""
    out = {}
    entries = refs["refs"]
    for key, value in entries.items():
        if key.endswith("/.zarray") and key.count("/") == 1:
            name = key[: -len("/.zarray")]
            meta = load(value)
            attrs = load(entries.get(f"{name}/.zattrs", "{}"))
            out[name] = Info(attrs.get("_ARRAY_DIMENSIONS", []), meta["shape"],
                             meta["chunks"], attrs, meta)
    return out


def combine(scanned: list[tuple[Path, dict]], args: argparse.Namespace) -> dict:
    files = [path for path, _ in scanned]
    singles = [refs for _, refs in scanned]
    if len(singles) == 1:
        return singles[0]
    concat = args.concat_dim
    tables = [arrays(refs) for refs in singles]
    for path, table in zip(files, tables):
        dims = {d for info in table.values() for d in info.dims}
        absent = [d for d in concat if d not in dims]
        if absent:
            raise Failure(f"{path} has no dimension {', '.join(absent)} (it has "
                          f"{', '.join(sorted(dims)) or 'none'}); choose with --concat-dim")
    # Copied from the first file that has them: arrays without a concat
    # dimension in any of the files (with one directory per variable, the
    # first file may lack the vertical coordinate of a later one).
    identical = sorted({name for table in tables for name, info in table.items()
                        if not set(info.dims) & set(concat)} | set(args.identical or []))
    coo_map = {}
    if args.decode_times:
        for dim in concat:
            units = next((t[dim].attrs.get("units") for t in tables if dim in t), None)
            if isinstance(units, str) and " since " in units:
                coo_map[dim] = f"cf:{dim}"
    if coo_map:
        require("cftime", why=" (needed to decode times; --no-decode-times "
                              "if every file uses the same units)")
    log.debug("joining along %s; copied from the first file that has them: %s; decoded: %s",
              ", ".join(concat), ", ".join(identical) or "nothing",
              ", ".join(coo_map) or "nothing")
    options = {"concat_dims": concat, "identical_dims": identical, "coo_map": coo_map or None}

    from kerchunk.combine import MultiZarrToZarr
    with warnings.catch_warnings():
        if not args.verbose:
            warnings.simplefilter("ignore")
        starts, holes = start_positions(singles, options)
        if any(holes):
            gaps = [(path, hole) for path, hole in zip(files, holes) if hole]
            lines = [(f"cannot join along {'/'.join(concat)}: these files lack steps that "
                      "other files have, and kerchunk would put their data in the wrong place:")]
            lines += [f"  {path} (missing {', '.join(hole)})" for path, hole in gaps[:5]]
            if len(gaps) > 5:
                lines.append(f"  and {len(gaps) - 5} more")
            lines.append("leave these files out, or make separate references for them")
            raise Failure("\n".join(lines))
        split = fit_chunk_grid(singles, tables, files, starts, concat,
                               skip=set(identical) | set(concat))
        if split:
            log.info("split the chunks of %s into single %s steps, so that all files fit",
                     ", ".join(split), "/".join(concat))
        return MultiZarrToZarr(singles, **options).translate()


def start_positions(singles: list[dict], options: dict
                    ) -> tuple[list[dict[str, int]], list[list[str]]]:
    """Where kerchunk will put each file along each concat dimension.

    kerchunk puts a file's steps one after the other from the position of its
    smallest coordinate value, so also returns, per file, the steps missing
    in between (shown as text); with those the file would land wrongly.
    """
    import numpy as np
    from kerchunk.combine import MultiZarrToZarr

    class Probe(MultiZarrToZarr):
        """Records the coordinate values of each file that the first pass reads."""

        seen: list[dict[str, Any]]

        def _get_value(self, index, z, var, fn=None):
            value = super()._get_value(index, z, var, fn=fn)
            self.seen[index][var] = value
            return value

    probe = Probe(singles, **options)
    probe.seen = [{} for _ in singles]
    probe.first_pass()
    starts, holes = [], []
    for seen in probe.seen:
        start, hole = {}, []
        for dim, value in seen.items():
            values = sorted(set(np.ravel(value).tolist() if isinstance(value, np.ndarray)
                                else value if isinstance(value, (list, tuple)) else [value]))
            axis = probe.coos[dim]
            first = int(np.searchsorted(axis, values[0]))
            last = int(np.searchsorted(axis, values[-1]))
            start[dim] = first
            if last - first + 1 != len(values):
                have = set(values)
                hole += [str(v) for v in axis[first:last + 1].tolist() if v not in have][:3]
        starts.append(start)
        holes.append(hole)
    return starts, holes


def fit_chunk_grid(singles: list[dict], tables: list[dict[str, Info]], files: list[Path],
                   starts: list[dict[str, int]], concat: list[str], skip: set[str]) -> list[str]:
    """Make the chunks of every array line up along the concat dimensions.

    kerchunk needs the same chunks in every file and puts a file's chunks at
    (start // chunk size): a file with fewer steps per chunk fails, one that
    starts between chunk boundaries lands in the wrong place. Uncompressed
    chunks that do not line up are split into single steps; compressed ones
    cannot be, so stop with an error naming the files. Returns the arrays split.
    """
    split = []
    for name in sorted({name for table in tables for name in table} - skip):
        holders = [i for i, table in enumerate(tables) if name in table]
        first = tables[holders[0]][name]
        for i in holders:
            dims = tables[i][name].dims
            if dims != first.dims:
                raise Failure(f"{name} has dimensions ({', '.join(first.dims)}) in "
                              f"{files[holders[0]]} but ({', '.join(dims)}) in {files[i]}")
        for dim in concat:
            if dim not in first.dims:
                continue
            axis = first.dims.index(dim)
            infos = [tables[i][name] for i in holders]
            size = Counter(info.chunks[axis] for info in infos).most_common(1)[0][0]
            misfits = [i for i, info in zip(holders, infos)
                       if info.chunks[axis] != size or starts[i][dim] % size]
            rest = {tuple(c for k, c in enumerate(info.chunks) if k != axis) for info in infos}
            if len(rest) > 1:
                raise Failure(f"cannot join {name}: its chunks differ between files in "
                              f"other dimensions than {dim} ({', '.join(map(str, rest))})")
            if not misfits:
                continue
            if all(can_split(singles[i], name, tables[i][name], axis) for i in holders):
                for i in holders:
                    tables[i][name] = split_steps(singles[i], name, tables[i][name], axis)
                split.append(name)
                continue
            lines = [(f"cannot join {name} along {dim}: its chunks hold {size} steps, "
                      "and these files do not fit that grid:")]
            for i in misfits[:5]:
                chunk = tables[i][name].chunks[axis]
                why = (f"chunks of {chunk} steps" if chunk != size else
                       f"starts at {dim} step {starts[i][dim]}, not a multiple of {size}")
                lines.append(f"  {files[i]} ({why})")
            if len(misfits) > 5:
                lines.append(f"  and {len(misfits) - 5} more")
            compressed = any(tables[i][name].meta.get("compressor") or
                             tables[i][name].meta.get("filters") for i in holders)
            lines.append(("compressed chunks" if compressed else "these chunks") +
                         " cannot be split into single steps, so leave these files out")
            raise Failure("\n".join(lines))
    return split


def chunk_refs(refs: dict, name: str) -> list[tuple[str, Any]]:
    return [(key, value) for key, value in refs["refs"].items()
            if key.startswith(f"{name}/") and not key[len(name) + 1:].startswith(".")]


def itemsize(meta: dict) -> int | None:
    import numpy as np
    try:
        dtype = np.dtype(meta["dtype"])
    except TypeError:
        return None
    return None if dtype.hasobject or dtype.itemsize == 0 else dtype.itemsize


def can_split(refs: dict, name: str, info: Info, axis: int) -> bool:
    """Whether each step along axis is a byte range of its own in every chunk."""
    size = itemsize(info.meta)
    if (info.meta.get("compressor") or info.meta.get("filters") or size is None
            or any(c != 1 for c in info.chunks[:axis])):
        return False
    full = math.prod(info.chunks) * size
    return all(isinstance(value, list) and len(value) == 3 and value[2] == full
               for _, value in chunk_refs(refs, name))


def split_steps(refs: dict, name: str, info: Info, axis: int) -> Info:
    """Turn every chunk of an uncompressed array into one chunk per step along axis."""
    entries = refs["refs"]
    steps = info.chunks[axis]
    step_bytes = math.prod(info.chunks[axis + 1:]) * itemsize(info.meta)
    sep = info.meta.get("dimension_separator") or "."
    for key, (url, offset, _) in chunk_refs(refs, name):
        del entries[key]
        index = [int(i) for i in key[len(name) + 1:].split(sep)]
        for step in range(steps):
            position = index[axis] * steps + step
            if position >= info.shape[axis]:  # padding of an edge chunk
                break
            new = [*index[:axis], position, *index[axis + 1:]]
            entries[f"{name}/{sep.join(map(str, new))}"] = [url, offset + step * step_bytes,
                                                             step_bytes]
    chunks = [1 if k == axis else c for k, c in enumerate(info.chunks)]
    meta = {**info.meta, "chunks": chunks}
    entries[f"{name}/.zarray"] = json.dumps(meta)
    return info._replace(chunks=chunks, meta=meta)


def expand_templates(refs: dict) -> dict:
    """Parquet references have no URL templates: write the URLs out."""
    templates = refs.get("templates") or {}
    if not templates:
        return refs
    entries = {}
    for key, value in refs["refs"].items():
        if isinstance(value, list) and value and isinstance(value[0], str):
            url = value[0]
            for name, base in templates.items():
                url = url.replace("{{" + name + "}}", base)
            value = [url, *value[1:]]
        entries[key] = value
    return {k: v for k, v in refs.items() if k != "templates"} | {"refs": entries}


def remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def write(refs: dict, args: argparse.Namespace) -> None:
    """Write next to the output first, so readers never see half a file."""
    out = args.output
    tmp = out.with_name(f".{out.name}.tmp")
    remove(tmp)
    try:
        if args.format == "json":
            tmp.write_text(json.dumps(refs))
        else:
            from kerchunk.df import refs_to_dataframe
            refs_to_dataframe(expand_templates(refs), str(tmp), record_size=args.record_size)
        remove(out)
        tmp.rename(out)
    except BaseException:
        remove(tmp)
        raise


def summary(refs: dict) -> str:
    found = arrays(refs)
    sizes: dict[str, int] = {}
    for info in found.values():
        for dim, size in zip(info.dims, info.shape):
            sizes.setdefault(dim, size)
    variables = [name for name in found if name not in sizes]
    return (" ".join(f"{d}={s}" for d, s in sizes.items()) +
            f"; {len(variables)} variables: {', '.join(variables)}")


# Main --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args)
    try:
        out = args.output
        if not out.parent.is_dir():
            raise Failure(f"no such directory: {out.parent}")
        if (out.exists() or out.is_symlink()) and not args.force:
            raise Failure(f"{out} exists (--force replaces it)")
        require("kerchunk.hdf", "kerchunk.netCDF3", "kerchunk.combine")
        if args.format == "parquet":
            require("kerchunk.df", "fastparquet", why=" (needed for Parquet)")

        files = find_inputs(args.inputs, args.pattern)
        if out.resolve() in files:
            raise Failure(f"{out} is one of the inputs")
        log.info("scanning %d files", len(files))
        scanned = scan_all(files, args)
        refs = combine(scanned, args)
        write(refs, args)
        log.info("wrote %s (%s, %d files): %s", out, args.format, len(scanned), summary(refs))
        return 0
    except Failure as e:
        log.error("%s", e)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        if args.verbose:
            raise
        log.error("%s (--verbose shows the traceback)", describe(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
