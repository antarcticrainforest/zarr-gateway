// The demo page: a file path in, Zarr URLs out, with the store's metadata
// and gridlook. Every request goes to this page's own origin, which is nginx
// (demo/nginx.conf.in); the URLs handed out use the public URL, if one is
// configured, so they also work for people who reach the demo differently.

const $ = (id) => document.getElementById(id);

// Requests from this page: relative to it, so the demo also works when a
// front proxy mounts it under a path.
const page = new URL(".", location.href);
const local = (path) => new URL(path.replace(/^\/+/, ""), page).href;

const config = await fetch(local("config.json"), { cache: "no-store" })
  .then((r) => (r.ok ? r.json() : {}))
  .catch(() => ({}));

// URLs for others: the public URL from demo/run.sh --public-url, else ours.
const base = (config.publicUrl || page.href).replace(/\/+$/, "");
const shared = (path) => `${base}/${path.replace(/^\/+/, "")}`;

// A file is addressed by its absolute path with a known extension replaced
// by ".zarr" (tas.nc -> tas.zarr); with `full`, the name is kept
// (tas.nc.zarr), for when the short form matches several files.
const EXTENSIONS = ["nc", "nc4", "netcdf", "cdf", "h5", "hdf5", "he5", "hdf", "grib2", "grb2", "grib", "grb", "json", "parq", "parquet"];
const storePath = (path, full) => {
  const m = path.match(/^(.*\/[^/]+)\.([^./]+)$/);
  return (!full && m && EXTENSIONS.includes(m[2].toLowerCase()) ? m[1] : path) + ".zarr";
};
const encodePath = (path) => path.split("/").map(encodeURIComponent).join("/");

class GatewayError extends Error {}

const REASONS = {
  403: "This path is not under a directory the gateway serves.",
  404: "No such file.",
  422: "The gateway cannot read this file as netCDF, HDF5 or GRIB.",
  502: "The gateway does not answer. Is it running?",
  504: "The gateway took too long to answer.",
};

async function failure(response, what) {
  const text = (await response.text().catch(() => "")).trim();
  const detail = text && !text.startsWith("<") ? text : "";
  const reason = REASONS[response.status] || `${what} failed (HTTP ${response.status}).`;
  return new GatewayError(detail && !reason.toLowerCase().includes(detail.toLowerCase()) ? `${reason} ${detail}` : reason);
}

// Gateway paths for one file: python and browser profile, and what kind of
// access they give.
async function resolve(path) {
  // Files under a public prefix have a plain URL that names the file.
  const direct = (profile, full) => `/z/-/${profile}${encodePath(storePath(path, full))}`;
  let full = false;
  let response = await fetch(local(direct("python", full)) + "/.zmetadata");
  if (response.status === 409) {
    full = true;
    response = await fetch(local(direct("python", full)) + "/.zmetadata");
  }
  if (response.ok) {
    return { python: direct("python", full), browser: direct("browser", full), link: false };
  }
  // 401: not public. Ask for a signed link; nginx adds the gateway's token.
  if (response.status !== 401) throw await failure(response, "Opening the file");
  response = await fetch(local("api/links"), {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (response.status === 403) {
    const text = await response.text();
    if (text.includes("disabled")) {
      throw new GatewayError("This file is not under a public prefix, and the gateway does not hand out links (links.allow_public).");
    }
    throw new GatewayError(REASONS[403]);
  }
  if (!response.ok) throw await failure(response, "Creating a link");
  const made = await response.json();
  return { python: made.python, browser: made.browser, link: true, expires: made.expires_at };
}

// Copy, also where the clipboard API is missing (plain http off localhost).
async function copy(text, button) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = Object.assign(document.createElement("textarea"), { value: text });
    area.style.cssText = "position:fixed;opacity:0";
    document.body.append(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    if (!ok) {
      prompt("Copy:", text);
      return;
    }
  }
  const label = button.textContent;
  button.textContent = "Copied";
  setTimeout(() => (button.textContent = label), 1200);
}

function status(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

const formatExpiry = (seconds) =>
  new Date(seconds * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

// The metadata view from @freva-org/data-inspector, which demo/run.sh puts
// into demo/run/vendor; loaded on first use.
let inspector = null;
async function showMetadata(url) {
  const target = $("metadata");
  target.replaceChildren();
  try {
    inspector ??= await import(local("vendor/data-inspector.mjs"));
    target.innerHTML = await inspector.loadZarrMetadataHtml(url, { getAuthHeaders: () => ({}), mainColor: "#3aa9a5" });
  } catch (e) {
    target.textContent = `Cannot show the metadata: ${e.message}`;
  }
}

// gridlook over the whole window. Our own copy under /gridlook/, so the
// globe loads from this origin like everything else.
let globeUrls = null;
function openGlobe() {
  const dialog = $("globe");
  $("globe-title").textContent = globeUrls.title;
  $("globe-open").href = globeUrls.shared;
  $("globe-frame").src = globeUrls.local;
  dialog.showModal();
}
$("globe-close").addEventListener("click", () => $("globe").close());
$("globe").addEventListener("close", () => {
  $("globe-frame").src = "about:blank";
  $("visualise").focus();
});
$("globe-full").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $("globe").requestFullscreen?.().catch(() => {});
});
document.addEventListener("fullscreenchange", () => {
  $("globe-full").textContent = document.fullscreenElement ? "Exit full screen" : "Full screen";
});
$("visualise").addEventListener("click", openGlobe);

let current = 0;
async function open(path) {
  path = path.trim().replace(/(.)\/+$/, "$1");
  const ticket = ++current;
  $("result").hidden = true;
  if (!path) return status("");
  if (!path.startsWith("/")) return status("Enter an absolute path, starting with /.", true);

  const here = new URL(location.href);
  here.searchParams.set("path", path);
  history.replaceState(null, "", here);

  status("Opening…");
  $("go").disabled = true;
  const started = performance.now();
  let store;
  try {
    store = await resolve(path);
  } catch (e) {
    if (ticket === current) status(e instanceof GatewayError ? e.message : `Request failed: ${e.message}`, true);
    return;
  } finally {
    $("go").disabled = false;
  }
  if (ticket !== current) return;
  const elapsed = performance.now() - started;

  const python = shared(store.python);
  const browser = shared(store.browser);
  const name = path.split("/").pop();
  $("store-name").textContent = decodeURIComponent(store.python.split("/").pop());
  $("access").textContent = store.link
    ? store.expires
      ? `Signed link until ${formatExpiry(store.expires)}`
      : "Signed link, never expires"
    : "Public, no token needed";
  $("timing").textContent = `opened in ${elapsed < 10 ? elapsed.toFixed(1) : Math.round(elapsed)} ms`;
  $("url-python").textContent = python;
  $("url-browser").textContent = browser;
  $("snippet").textContent = `import xarray as xr\n\nds = xr.open_zarr(\n    "${python}",\n    consolidated=True,\n    zarr_format=2,\n)`;
  globeUrls = {
    title: name,
    local: `${local("gridlook/")}#${local(store.browser)}`,
    shared: `${shared("gridlook/")}#${browser}`,
  };
  $("globe-link").href = globeUrls.shared;
  status("");
  $("result").hidden = false;
  await showMetadata(local(store.python));
}

for (const button of document.querySelectorAll("[data-copy]")) {
  button.addEventListener("click", () => copy($(button.dataset.copy).textContent, button));
}

$("open").addEventListener("submit", (event) => {
  event.preventDefault();
  open($("path").value);
});

// Shortcuts: the directories the demo serves; a click starts the path.
if (config.dirs?.length) {
  const dirs = $("dirs");
  dirs.append(Object.assign(document.createElement("span"), { textContent: "Served:" }));
  const isPublic = (dir) => (config.public || []).some((p) => dir === p || dir.startsWith(`${p}/`));
  for (const dir of [...config.dirs, ...(config.public || []).filter((p) => !config.dirs.includes(p))]) {
    const button = Object.assign(document.createElement("button"), { type: "button", textContent: dir });
    if (isPublic(dir)) button.append(Object.assign(document.createElement("small"), { textContent: "public" }));
    button.addEventListener("click", () => {
      $("path").value = `${dir.replace(/\/+$/, "")}/`;
      $("path").focus();
    });
    dirs.append(button);
  }
  dirs.hidden = false;
}

$("theme").addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("zg-demo-theme", theme);
  } catch {}
});

const initial = new URLSearchParams(location.search).get("path");
if (initial) {
  $("path").value = initial;
  open(initial);
} else {
  $("path").focus();
}
