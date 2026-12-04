"""Joining many files into one store over HTTP, compared with xarray."""

from __future__ import annotations

import glob
import json
import os
import resource
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest
import xarray as xr

from conftest import HERE, TOKEN, _start, gateway_binary
from test_links import KEY, write_config

MAX_FILES = 40


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """Served files to join, a public prefix, links on, aggregates on."""
    base = tmp_path_factory.mktemp("joins")
    data = base / "data"
    subprocess.run([sys.executable, str(HERE / "make_aggregates.py"), str(data)], check=True)
    many = data / "many"
    many.mkdir()
    for i in range(MAX_FILES + 1):
        (many / f"f{i:02d}.nc").write_bytes(b"")
    outside = base / "outside"
    outside.mkdir()
    shutil.copy(data / "public/tas_2023.nc", outside / "tas.nc")
    config = write_config(base / "gateway.toml", f"""
token = "{TOKEN}"
dirs = ["data"]
public = ["data/public"]

[links]
allow_public = true
key = "{KEY}"

[aggregates]
dir = "joined"
max_files = {MAX_FILES}
""")
    proc, url = _start(gateway_binary(), [], ["--config", str(config)])
    yield url, data, base
    proc.terminate()
    proc.wait(timeout=10)


def call(url, body=None, token=TOKEN):
    """POST `body` (or GET without one) with the token; (status, headers, JSON or text)."""
    sep = "&" if "?" in url else "?"
    req = urllib.request.Request(
        f"{url}{sep}token={urllib.parse.quote(token)}",
        data=None if body is None else json.dumps(body).encode(),
        method="GET" if body is None else "POST",
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            status, headers, raw = r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        status, headers, raw = e.code, e.headers, e.read()
    headers = {k.lower(): v for k, v in headers.items()}
    try:
        return status, headers, json.loads(raw)
    except ValueError:
        return status, headers, raw.decode(errors="replace")


def join(url, timeout=60, **body):
    """Ask for an aggregate and wait until it is built (or failed)."""
    status, headers, answer = call(f"{url}/api/aggregates", body)
    assert status in (200, 201), answer
    deadline = time.time() + timeout
    while answer["status"] == "building":
        assert time.time() < deadline, answer
        time.sleep(0.2)
        status, _, answer = call(url + answer["status_url"])
        assert status == 200, answer
    return answer


def reference(*dirs):
    """What xarray makes of the same files: per directory along time, then merged."""
    parts = [xr.open_mfdataset(sorted(glob.glob(f"{d}/*.nc")), combine="by_coords",
                               combine_attrs="drop_conflicts") for d in dirs]
    return xr.merge(parts, join="outer", combine_attrs="drop_conflicts").load()


def same(ds, ref):
    return ds.load().drop_attrs().identical(ref.drop_attrs())


def test_files_join_like_xarray(site):
    url, data, _ = site
    files = sorted(str(p) for p in (data / "era5").glob("*/*.nc"))
    status, headers, first = call(f"{url}/api/aggregates", {"files": files})
    assert status in (200, 201)
    assert headers["location"] == f"/api/aggregates/{first['id']}"
    ready = join(url, files=files)
    assert ready["status"] == "ready", ready
    assert ready["files"] == 9 and ready["dims"]["time"] == 35
    assert set(ready["variables"]) == {"a_tas", "b_ta", "zmla"}
    assert any("comment" in w for w in ready["warnings"])
    ref = reference(*sorted((data / "era5").iterdir()))
    for profile in ("python", "browser"):
        ds = xr.open_zarr(f"{url}/a/{TOKEN}/{profile}/{ready['store']}", consolidated=True)
        assert same(ds, ref), profile
        assert ds.attrs["source"] == "test" and "history" not in ds.attrs


def test_patterns_give_the_same_aggregate(site):
    url, data, _ = site
    files = sorted(str(p) for p in (data / "era5").glob("*/*.nc"))
    by_files = join(url, files=files)
    by_pattern = join(url, patterns=[f"{data}/era5/*/*_202[3-5].nc"])
    assert by_pattern["id"] == by_files["id"]
    # Already built: answered at once.
    status, _, answer = call(f"{url}/api/aggregates", {"patterns": [f"{data}/era5/*/*.nc"]})
    assert (status, answer["status"]) == (200, "ready")
    # Another dimension is another aggregate.
    assert join(url, files=files, concat_dim="lat")["id"] != by_files["id"]


def test_units_bounds_and_compressed_chunks(site):
    url, data, _ = site
    ready = join(url, patterns=[f"{data}/zlib/*.nc"])
    assert ready["status"] == "ready", ready
    ds = xr.open_zarr(f"{url}/a/{TOKEN}/python/{ready['store']}", consolidated=True)
    assert same(ds, reference(data / "zlib"))
    assert ds.time.encoding["units"] == "days since 2023-01-01"


def test_bounds_in_every_directory(site):
    # CMOR layout: each variable's files carry the same time bounds.
    url, data, _ = site
    ready = join(url, patterns=[f"{data}/cmor/*/*.nc"])
    assert ready["status"] == "ready", ready
    assert set(ready["variables"]) == {"pr", "tas", "time_bnds"} and ready["dims"]["time"] == 35
    ds = xr.open_zarr(f"{url}/a/{TOKEN}/python/{ready['store']}", consolidated=True)
    assert same(ds, reference(data / "cmor/pr", data / "cmor/tas"))


def test_scalar_coordinates_per_variable(site):
    # height is 2 m for hurs and tas, 10 m for sfcWind: each gets its own.
    url, data, _ = site
    ready = join(url, patterns=[f"{data}/levels/*/*.nc"])
    assert ready["status"] == "ready", ready
    assert {"height_hurs", "height_sfcWind", "height_tas"} <= set(ready["variables"])
    assert any(w.startswith("height differs between variables") for w in ready["warnings"])
    ds = xr.open_zarr(f"{url}/a/{TOKEN}/python/{ready['store']}", consolidated=True)
    parts = [reference(d).rename({"height": f"height_{d.name}"}) for d in sorted((data / "levels").iterdir())]
    ref = xr.merge(parts, join="outer", combine_attrs="drop_conflicts")
    assert same(ds, ref)
    assert float(ds.sfcWind.height_sfcWind) == 10.0 and float(ds.tas.height_tas) == 2.0


def test_grid_mappings_compare_by_attributes(site):
    # rotated_pole holds a char that differs between clivi and lai; only its
    # attributes define the grid.
    url, data, _ = site
    ready = join(url, patterns=[f"{data}/gridmap/*/*.nc"])
    assert ready["status"] == "ready", ready
    ds = xr.open_zarr(f"{url}/a/{TOKEN}/python/{ready['store']}", consolidated=True)
    assert ds["rotated_pole"].attrs["grid_north_pole_latitude"] == 39.25
    # xarray would stack rotated_pole along time: compared without it.
    parts = [xr.open_mfdataset(sorted(glob.glob(f"{data}/gridmap/{v}/*.nc")), combine="by_coords",
                               combine_attrs="drop_conflicts", drop_variables=["rotated_pole"])
             for v in ("clivi", "lai")]
    ref = xr.merge(parts, join="outer", combine_attrs="drop_conflicts").load()
    assert same(ds.drop_vars("rotated_pole"), ref)
    # Another pole is another grid.
    failed = join(url, patterns=[f"{data}/gridpole/*/*.nc"])
    assert failed["status"] == "failed"
    reasons = [e["reason"] for e in failed["errors"]]
    assert any("grid_north_pole_latitude is 40.0, but 39.25" in r for r in reasons), reasons


def test_every_problem_is_listed(site):
    url, data, _ = site
    failed = join(url, patterns=[f"{data}/gap/*/*.nc"])
    assert failed["status"] == "failed"
    [problem] = failed["errors"]
    assert problem["file"] == str(data / "gap/zmla/zmla_2024.nc")
    assert "2024-06-01" in problem["reason"]
    status, _, _ = call(f"{url}/a/{TOKEN}/python/{failed['store']}/.zmetadata")
    assert status == 404


def test_braces_and_exclusions(site):
    # hurs and tas are at 2 m, sfcWind at 10 m: leaving sfcWind out keeps
    # one `height`, whichever way the files are chosen.
    url, data, _ = site
    levels = data / "levels"
    minus = join(url, patterns=[f"{levels}/*/*.nc", f"!{levels}/sfcWind/*.nc"])
    braces = join(url, patterns=[f"{levels}/{{hurs,tas}}/*.nc"])
    assert minus["status"] == "ready", minus
    assert braces["id"] == minus["id"]
    assert set(minus["variables"]) == {"hurs", "tas", "height", "time_bnds"}
    ds = xr.open_zarr(f"{url}/a/{TOKEN}/python/{minus['store']}", consolidated=True)
    assert same(ds, reference(levels / "hurs", levels / "tas"))
    # One year left out of one variable leaves a gap, named as such.
    gap = join(url, patterns=[f"{levels}/*/*.nc", f"!{levels}/tas/tas_2023.nc"])
    assert gap["status"] == "failed" and "tas" in gap["errors"][0]["reason"]

    post = lambda body: call(f"{url}/api/aggregates", body)
    status, _, answer = post({"patterns": [f"{levels}/*/*.nc", f"!{levels}/uas/*.nc"]})
    assert status == 400 and answer["errors"][0]["reason"] == "excludes no file", answer
    status, _, answer = post({"patterns": [f"{levels}/tas/*.nc", f"!{levels}/*/*.nc"]})
    assert status == 400 and "leave no file" in answer["error"], answer
    status, _, answer = post({"patterns": [f"{levels}/^(hurs|tas)/*.nc"]})
    assert status == 400 and "not regular expressions" in answer["errors"][0]["reason"], answer


def test_preview_before_joining(site):
    url, data, _ = site
    levels = data / "levels"
    pattern, minus = f"{levels}/*/*.nc", f"!{levels}/sfcWind/*.nc"
    status, _, answer = call(f"{url}/api/patterns", {"patterns": [pattern, minus]})
    assert status == 200, answer
    assert answer["files"] == 6 and answer["max_files"] == MAX_FILES
    seen = {e["entry"]: e for e in answer["entries"]}
    assert (seen[pattern]["files"], seen[pattern]["excluded"]) == (9, 3)
    groups = {g["name"]: (g["files"], g["excluded"]) for g in seen[pattern]["groups"]}
    assert groups == {"hurs": (3, 0), "sfcWind": (3, 3), "tas": (3, 0)}
    assert seen[minus]["kind"] == "exclusion" and seen[minus]["files"] == 3
    # A * in the file name groups nothing, so nothing is listed.
    status, _, answer = call(f"{url}/api/patterns", {"patterns": [f"{levels}/tas/*.nc"]})
    assert status == 200 and "groups" not in answer["entries"][0], answer
    # Nothing is built, and problems are answered, not refused.
    status, _, answer = call(f"{url}/api/patterns", {"patterns": [f"{levels}/^tas/*.nc"]})
    assert status == 200 and "not regular expressions" in answer["entries"][0]["problems"][0]["reason"]
    status, _, _ = call(f"{url}/api/patterns", {"patterns": [pattern]}, token="wrong")
    assert status == 401


def test_requests_are_checked(site):
    url, data, base = site
    post = lambda body: call(f"{url}/api/aggregates", body)
    status, _, answer = post({"files": [str(data / "era5/zmla/zmla_2023.nc"), str(data / "nope.nc")]})
    assert status == 400 and answer["errors"][0]["file"].endswith("nope.nc")
    assert post({"files": [str(base / "outside/tas.nc")]})[0] == 403
    assert post({"patterns": [f"{base}/outside/*.nc"]})[0] == 403
    assert post({"patterns": [f"{data}/../outside/*.nc"]})[0] == 400
    assert post({"patterns": [f"{data}/**/*.nc"]})[0] == 400
    assert post({"patterns": [f"{data}/era5/*/*.grib"]})[0] == 400
    assert post({"patterns": ["era5/*/*.nc"]})[0] == 400
    assert post({})[0] == 400
    assert post({"files": [str(data / "era5/zmla/zmla_2023.nc")], "concat_dim": ""})[0] == 400
    status, _, answer = post({"patterns": [f"{data}/many/*.nc"]})
    assert status == 413, answer
    assert post({"files": [str(data / "era5/zmla/zmla_2023.nc")]})[0] in (200, 201)
    assert call(f"{url}/api/aggregates", {"patterns": [f"{data}/zlib/*.nc"]}, token="wrong")[0] == 401


def test_who_may_read(site):
    url, data, _ = site
    private = join(url, patterns=[f"{data}/zlib/*.nc"])
    public = join(url, patterns=[f"{data}/public/*.nc"])
    get = lambda path: call(url + path, token="")[0]
    assert get(f"/a/-/python/{private['store']}/.zmetadata") == 401
    assert get(f"/a/-/python/{public['store']}/.zmetadata") == 200
    assert get(f"/a/-/python/{'0' * 32}.zarr/.zmetadata") == 401
    assert get(f"/a/{TOKEN}/python/{'0' * 32}.zarr/.zmetadata") == 404
    assert get(f"/a/{TOKEN}/python/nonsense.zarr") == 404
    assert call(f"{url}/api/aggregates/{'0' * 32}")[0] == 404
    assert call(f"{url}/api/aggregates/{private['id']}", token="wrong")[0] == 401


def test_signed_links_open_aggregates(site):
    url, data, _ = site
    ready = join(url, patterns=[f"{data}/zlib/*.nc"])
    status, _, made = call(f"{url}/api/links", {"aggregate": ready["id"], "expires": 1})
    assert status == 200, made
    assert made["browser"].endswith(f"/browser/{ready['store']}")
    ds = xr.open_zarr(url + made["python"], consolidated=True)
    assert same(ds, reference(data / "zlib"))
    assert call(f"{url}/api/links", {"aggregate": "0" * 32})[0] == 404
    assert call(f"{url}/api/links", {"aggregate": ready["id"], "path": "/x.nc"})[0] == 400
    # The aggregate is kept at least as long as the link lives.
    stored = Path(site[2]) / "joined" / f"{ready['id']}.json"
    assert stored.stat().st_mtime > time.time() + 0.9 * 86400


def test_changed_files_are_noticed(site):
    url, data, base = site
    work = data / "changing"
    shutil.copytree(data / "public", work)
    ready = join(url, patterns=[f"{work}/*.nc"])
    store = f"{url}/a/{TOKEN}/python/{ready['store']}"
    assert call(f"{store}/tas/0.0.0")[0] == 200
    with open(work / "tas_2024.nc", "ab") as f:
        f.write(b"\0" * 100)
    time.sleep(5.5)  # opened files are trusted for 5 s
    status, _, answer = call(f"{store}/tas/12.0.0")
    assert status == 409, answer
    # Asking again builds it anew from the files as they are now.
    status, _, again = call(f"{url}/api/aggregates", {"patterns": [f"{work}/*.nc"]})
    assert status == 201, again
    assert join(url, patterns=[f"{work}/*.nc"])["status"] == "ready"
    assert call(f"{store}/tas/12.0.0")[0] == 200


def test_aggregates_off(gateway):
    status, _, answer = call(f"{gateway.base}/api/aggregates", {"files": ["/x.nc"]})
    assert status == 501, answer


def test_more_files_than_may_be_open(tmp_path):
    """150 netCDF4 files joined and read by a gateway allowed 128 open files."""
    import numpy as np
    import pandas as pd

    data = tmp_path / "data" / "lots"
    data.mkdir(parents=True)
    t = pd.date_range("2000-01-01", periods=150, freq="MS")
    rng = np.random.default_rng(3)
    for i, when in enumerate(t):
        xr.Dataset(
            {"tas": (("time", "lat", "lon"), rng.random((1, 4, 8)).astype("f4"))},
            coords={"time": [when], "lat": np.arange(4.0), "lon": np.arange(8.0)},
        ).to_netcdf(data / f"tas_{i:03d}.nc", engine="netcdf4",
                    encoding={"time": {"units": "days since 2000-01-01"}})
    config = write_config(tmp_path / "gateway.toml", f"""
token = "{TOKEN}"
dirs = ["data"]

[aggregates]
dir = "joined"
""")
    limit = lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    proc, url = _start(gateway_binary(), [], ["--config", str(config)], preexec_fn=limit)
    try:
        ready = join(url, timeout=120, patterns=[f"{data}/*.nc"])
        assert ready["status"] == "ready", ready
        assert ready["files"] == 150 and ready["dims"]["time"] == 150
        ds = xr.open_zarr(f"{url}/a/{TOKEN}/python/{ready['store']}", consolidated=True)
        assert same(ds, reference(data))
        # Twice: the second read reopens files the first one let go.
        assert same(xr.open_zarr(f"{url}/a/{TOKEN}/browser/{ready['store']}", consolidated=True), reference(data))
    finally:
        proc.terminate()
        proc.wait(timeout=10)
