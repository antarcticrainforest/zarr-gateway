# zarr-gateway

Serve netCDF, HDF5 and GRIB files as Zarr, on demand, without converting
them and without precomputed reference files.

A Zarr client (xarray, zarr-python, gridlook, …) asks for metadata and
chunks; the gateway answers by reading the original file: chunk bytes are
passed through untouched when the file's compression has a Zarr equivalent,
and decoded and re-encoded otherwise. Nothing is copied, indexed in advance
or stored on the side.

```console
$ zarr-gateway serve ~/data
zarr-gateway 0.1.0 serving /home/me/data
Portal:  http://127.0.0.1:8321/?token=3f9c0e…
Zarr:    http://127.0.0.1:8321/z/3f9c0e…/{python|browser}/{dataset id}
```

Open the portal, pick a file, copy its URL into gridlook or xarray:

```python
import xarray as xr
ds = xr.open_zarr("http://127.0.0.1:8321/z/<token>/python/<id>", consolidated=True, zarr_format=2)
```

## Status

Milestone 1: the data path, in **local mode** (one user, one directory).

| Format | Supported | Served as |
| --- | --- | --- |
| netCDF4 / HDF5 | chunked (deflate, shuffle, fletcher32), contiguous, compact layouts; root group; numeric and `char` types; unlimited dimensions; unwritten chunks | chunks passed through or transcoded |
| netCDF3 | classic, 64-bit offset, CDF-5; record and fixed variables | raw byte ranges, split into chunks |
| GRIB2 | product templates 4.0, 4.1, 4.8, 4.11; simple, complex, CCSDS, JPEG2000, PNG, run-length packing; bitmaps; regular lat/lon, regular and reduced Gaussian grids | decoded per message, with a decode cache |
| Zarr v2 output | `.zmetadata`, `.zgroup`, `.zattrs`, `.zarray`, chunk keys | for both client profiles |

Not yet: hardened multi-user mode (signed links, permission route, mTLS),
multi-file datasets, curated manifests, netCDF4 groups and string variables,
GRIB1, Zarr v3 output.

## How it works

**Two steps, as late as possible.** Opening a file reads only its metadata
(netCDF/HDF5 headers, GRIB section headers). An HDF5 chunk index is read on
the first chunk request for that variable. Descriptions are cached and
revalidated against the file's device, inode, size and mtime at most every
5 seconds, so a file that changes is picked up again.

**HDF5 is used for metadata only.** Chunk bytes are read with `pread` and
decoded in Rust, so chunk reads run in parallel and never take libhdf5's
global lock. GRIB values are decoded by the pure-Rust
[`grib`](https://crates.io/crates/grib) crate.

**Client profiles.** Each URL carries a profile:

- `python`: zarr-python and xarray understand shuffle and big-endian data, so
  everything with a Zarr equivalent is passed through untouched (HDF5
  shuffle+deflate becomes `filters: [shuffle]`, `compressor: zlib`; netCDF3
  stays raw big-endian).
- `browser`: zlib only, little-endian, and raw data compressed, because
  browsers are usually bandwidth-bound.

`zarr-gateway inspect FILE` shows, for every array, how it is stored and
whether each profile passes it through or transcodes it.

**Chunking of unchunked data.** Contiguous HDF5 datasets and netCDF3
variables have no chunks of their own. The gateway splits them along the
first dimension only, so every chunk is one byte range (or one record):
one row per chunk when rows are at least 64 KiB (typically one field per time
step), otherwise as many rows as fit in about 4 MiB.

**Fill values.** A variable's `_FillValue` becomes the Zarr `fill_value` and
unwritten chunks are answered with 404 (clients fill them). Without a
`_FillValue`, no fill value is advertised, as netCDF readers do, and
unwritten chunks are served filled with HDF5's fill value. Either way the
values match what netCDF readers return.

**GRIB arrays.** Fields are grouped into variables by discipline, parameter
category and number, level type, grid and product template. Ensemble member,
valid time and level become dimensions when they take more than one value
(single values become `GRIB_*` attributes). Reduced Gaussian grids are
served on a `values` dimension with computed `latitude`/`longitude`.
Spatial chunks hold up to 2²¹ points (8 MiB of float32); several chunks cut
from one message share a single decode through the cache.

## URLs

```text
GET /?token=…                          portal
GET /api/datasets?token=…              files under the root
GET /z/{token}/{profile}/{id}/{key}    Zarr v2 keys; {id} = base64url of the relative path
GET /healthz
```

The token sits in the path because Zarr clients append keys to the base URL
and lose query strings. Responses carry `ETag` (from the file identity) and
`Cache-Control: private`, answer `If-None-Match` with 304, and send CORS
headers including the private-network preflight Chrome asks for when a
public site such as gridlook talks to `127.0.0.1`.

## Local mode safety

- A random token is required by default, also on `127.0.0.1`: on shared
  login nodes other users can reach your loopback ports.
- `--no-token` is refused unless the address is loopback.
- The gateway refuses to run as root.
- Every path is resolved and must stay under the served directory; `..`,
  absolute paths and symlinks pointing outside are refused.

## Building

```console
cargo build --release          # target/release/zarr-gateway, one executable
```

libhdf5 is compiled from source and linked statically (needs `cmake` and a C
compiler); the binary only depends on the system libc. For a binary that runs
on older systems (e.g. RHEL 8, glibc 2.28):

```console
cargo install cargo-zigbuild
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28
```

With Nix: `nix develop` for a shell with the toolchain and test
dependencies, `nix build` for the package.

## Testing

```console
cargo test --workspace                                   # unit tests
pip install -r tests/conformance/requirements.txt
pytest tests/conformance                                 # as a normal user
```

The conformance suite generates netCDF3/netCDF4/HDF5/GRIB2 files covering
each supported feature, serves them, and checks that xarray reading through
the gateway gets exactly what reading the file directly gets: bit-for-bit
undecoded values, decoded values, dimensions and attributes, for both
profiles. GRIB fields are compared with ecCodes, including coordinates. It
also covers tokens, path confinement, 404s, ETags, HEAD and CORS.

`bench/replay.py` replays gridlook's request pattern (metadata, coordinates,
then one time step at a time over six connections) and reports per-chunk
server time; `bench/make_bench_data.py` creates test files.

## Roadmap

1. ~~Local mode, netCDF3/netCDF4/GRIB2, Zarr v2~~ (this release)
2. Hardened mode: root on a node with the data, permission and link-signing
   route behind mTLS, signed descriptors, JWT for private links
3. Multi-file datasets (concatenation, assembled chunks)
4. Curated manifests (Icechunk, kerchunk JSON/Parquet) with trusted and
   untrusted trust levels
5. Access events for tiering systems; staging of offline files
6. Zarr v3 output

## License

MIT License, see [LICENSE](LICENSE).
