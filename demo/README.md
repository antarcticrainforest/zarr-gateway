# Demo: zarr-gateway behind nginx

A proof of concept to show around: type the path of a netCDF, HDF5 or GRIB
file, get its Zarr URLs, see its metadata, and open it on gridlook's globe,
full screen if you like. nginx serves everything from one origin:

```
browser ── nginx :8080 ─┬─ /             the page (demo/ui)
                        ├─ /gridlook/    a copy of gridlook
                        └─ /z/-/  /s/    zarr-gateway on 127.0.0.1:8321
                           /api/links
```

## Start it

```console
$ just demo /work/bb1234/run1 --public /work/bb1234/run1/shared
```

or without just, after `cargo build --release`:

```console
$ demo/run.sh /work/bb1234/run1 --public /work/bb1234/run1/shared
```

This starts the gateway on loopback, serving the files under the given
directories, then nginx on `127.0.0.1:8080` in the foreground. Open
<http://127.0.0.1:8080/>. Ctrl-C stops both.

Needs `nginx` (NixOS: `nix shell nixpkgs#nginx`, Debian/Ubuntu:
`apt install nginx-light`), `curl`, and `unzip` or `python3`. Nothing runs
as root: nginx writes only to `demo/run/`, which also holds the logs.

The first start downloads two things into `demo/run/` and checks them
against pinned SHA-256 hashes:

- gridlook 1.9.0, the build inside the `jupyter-gridlook` wheel on PyPI,
  which is made to run under a sub-path;
- `@freva-org/data-inspector` 2610.1.1 from npm, for the metadata view
  waterpark uses.

## What the page does

For a file under a `--public` prefix it hands out the plain URL, which
names the file: `/z/-/python/work/bb1234/run1/shared/tas.zarr`. For
everything else it asks the gateway for a signed link, valid for one day
(`demo/gateway.toml`): `/s/<link>/python/tas.zarr`. Either way you get

- the URL for xarray and zarr-python, and one for gridlook and zarr.js,
- an `xr.open_zarr(...)` snippet,
- the metadata as xarray shows it,
- **Visualise**: gridlook over the whole window. **Full screen** in its bar
  hides everything else; Esc comes back.

`?path=/work/...` in the page's address opens a file right away, so you can
prepare the files to show as bookmarks.

## Showing it to others

By default nginx listens on loopback only. Three ways to reach it:

- **SSH tunnel** from your laptop: `ssh -L 8080:localhost:8080 HOST`, then
  open <http://localhost:8080/> there.
- **Open the port**: `--listen 0.0.0.0:8080`. The page builds URLs from the
  address in the browser, so they work for everyone who uses the same one.
- **Behind an https proxy** that forwards, say,
  `https://demo.example.org/zarr/` to nginx: add
  `--public-url https://demo.example.org/zarr`, and the page hands out URLs
  under that address. It reads everything itself relative to its own
  address, so a path prefix works.

`--public-url` changes only the URLs the page hands out (and the "new tab"
links). The page and the globe inside it keep using the address in the
browser, so the demo still works when you reach it through a tunnel.

## Why gridlook is served from here

<https://gridlook.pages.dev> is https. It cannot read Zarr from a plain http
address (mixed content), and recent Chrome asks for permission before a
public site reads from a private network. Served from the same origin as
the data, gridlook has neither problem. Once the gateway runs behind https
under a public name, the hosted gridlook works as well.

## Security, as far as a demo goes

- The gateway listens on loopback and gets a fresh random token per start.
  Only nginx knows it: it adds the token to `POST /api/links` and does not
  proxy `/z/{token}/...` at all. Through nginx, only files under public
  prefixes and signed links can be read.
- Anyone who reaches nginx can create links to every file under the served
  directories. That is the gap hardened mode closes (who is asking, and may
  they read the file). Keep `--listen` on loopback or a network you trust.
- The link key lives in `demo/run/link.key`, so links survive restarts.
  Delete it to invalidate every link handed out so far.
- `demo/run/nginx.conf` contains the token and is created with mode 600.

## Options

```
demo/run.sh [OPTIONS] DIR...
  -l, --listen ADDR:PORT   where nginx listens [127.0.0.1:8080]
  -u, --public-url URL     address used in the URLs the page hands out
  -p, --public DIR         plain URLs for files under DIR (repeatable)
  -g, --gateway ADDR:PORT  where the gateway listens [127.0.0.1:8321]
  -c, --config FILE        gateway config [demo/gateway.toml]
      --upstream HOST:PORT use a gateway that is already running
      --bin FILE           gateway binary [target/release/zarr-gateway]
```

With `--upstream`, nginx goes in front of a gateway you started yourself,
for example on another node. Set `ZARR_GATEWAY_TOKEN` to its token (or
leave it unset for one started with `--no-token`), and enable
`links.allow_public` in its config if the page should hand out links.
Directories given then only appear as shortcuts on the page.

## Files

| | |
|---|---|
| `run.sh` | starts the gateway and nginx; downloads gridlook and the metadata view |
| `nginx.conf.in` | the nginx config; `run.sh` fills in paths, ports and the token |
| `gateway.toml` | the gateway's settings for the demo: links and encoding |
| `ui/` | the page: `index.html`, `app.js`, `app.css` |
| `run/` | created on start, not in git: rendered config, logs, downloads, link key |
