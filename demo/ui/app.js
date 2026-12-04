// The demo page: a file path in, or many files joined into one store, Zarr
// URLs out, with the store's metadata and gridlook. Every request goes to
// this page's own origin, which is nginx (demo/nginx.conf.in); the URLs
// handed out use the public URL, if one is configured, so they also work for
// people who reach the demo differently.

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

const post = (path, body) =>
  fetch(local(path), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

// A signed link for a file (`{path}`) or an aggregate (`{aggregate}`);
// nginx adds the gateway's token.
async function signedLink(what) {
  const response = await post("api/links", what);
  if (response.status === 403) {
    const text = await response.text();
    if (text.includes("disabled")) {
      throw new GatewayError("This is not public, and the gateway does not hand out links (links.allow_public).");
    }
    throw new GatewayError(REASONS[403]);
  }
  if (!response.ok) throw await failure(response, "Creating a link");
  const made = await response.json();
  return { python: made.python, browser: made.browser, link: true, expires: made.expires_at };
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
  // 401: not public.
  if (response.status !== 401) throw await failure(response, "Opening the file");
  return signedLink({ path });
}

// Gateway paths for a joined store: plain if all its files are public,
// else a signed link.
async function resolveJoined(state) {
  const direct = (profile) => `/a/-/${profile}/${state.store}`;
  const response = await fetch(local(direct("python")) + "/.zmetadata");
  if (response.ok) return { python: direct("python"), browser: direct("browser"), link: false };
  if (response.status !== 401 && response.status !== 404) throw await failure(response, "Opening the joined store");
  return signedLink({ aggregate: state.id });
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

const formatTime = (ms) =>
  ms < 10 ? `${ms.toFixed(1)} ms` : ms < 2000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;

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

// Hide whatever the last request showed.
function reset() {
  $("result").hidden = true;
  $("progress").hidden = true;
  $("problems").hidden = true;
  $("joined").hidden = true;
  status("");
}

// The result card, the same for one file and a joined store.
async function showStore(store, { title, timing, joined }) {
  const python = shared(store.python);
  const browser = shared(store.browser);
  $("store-name").textContent = title;
  // File names in the code font, "9 files joined along time" in the text font.
  $("store-name").classList.toggle("plain", Boolean(joined));
  $("globe-title").classList.toggle("plain", Boolean(joined));
  $("access").textContent = store.link
    ? store.expires
      ? `Signed link until ${formatExpiry(store.expires)}`
      : "Signed link, never expires"
    : "Public, no token needed";
  $("timing").textContent = timing;
  $("url-python").textContent = python;
  $("url-browser").textContent = browser;
  $("snippet").textContent = `import xarray as xr\n\nds = xr.open_zarr(\n    "${python}",\n    consolidated=True,\n    zarr_format=2,\n)`;
  globeUrls = {
    title,
    local: `${local("gridlook/")}#${local(store.browser)}`,
    shared: `${shared("gridlook/")}#${browser}`,
  };
  $("globe-link").href = globeUrls.shared;
  if (joined) showJoined(joined);
  status("");
  $("result").hidden = false;
  await showMetadata(local(store.python));
}

// What a joined store holds: dimensions, variables, notes.
function showJoined(state) {
  const dims = Object.entries(state.dims || {}).map(([d, n]) => `${d} ${n}`).join(" · ");
  const vars = state.variables || [];
  const named = vars.length > 8 ? `${vars.slice(0, 8).join(", ")} and ${vars.length - 8} more` : vars.join(", ");
  $("joined-dims").textContent = `${dims}; ${vars.length} variable${vars.length === 1 ? "" : "s"}: ${named}`;
  const notes = state.warnings || [];
  $("joined-notes").hidden = !notes.length;
  if (notes.length) {
    $("joined-notes").querySelector("summary").textContent =
      `${notes.length} note${notes.length === 1 ? "" : "s"} on what was left out`;
    $("joined-notes").querySelector("ul").replaceChildren(
      ...notes.map((n) => Object.assign(document.createElement("li"), { textContent: n })),
    );
  }
  $("joined").hidden = false;
}

let current = 0;
async function open(path) {
  path = path.trim().replace(/(.)\/+$/, "$1");
  const ticket = ++current;
  reset();
  if (!path) return;
  if (!path.startsWith("/")) return status("Enter an absolute path, starting with /.", true);

  remember(path);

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
  await showStore(store, {
    title: decodeURIComponent(store.python.split("/").pop()),
    timing: `opened in ${formatTime(performance.now() - started)}`,
  });
}

// Several files: added one by one (or pasted several lines at once), shown
// as a list, joined on request.

// Patterns have wildcards or braces; a leading "!" excludes what one matches.
const isExclusion = (line) => line.startsWith("!");
const isPattern = (line) => /[*?[{]/.test(line) || isExclusion(line);
// Absolute, after the "!" of an exclusion.
const isAbsolute = (line) => line.replace(/^!/, "").startsWith("/");
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
let items = [];

// The address keeps the list (`join=`, repeated) and the inspected file
// (`path=`), so a reload or a bookmark brings them back.
function remember(path) {
  const here = new URL(location.href);
  here.searchParams.delete("join");
  for (const item of items) here.searchParams.append("join", item);
  if (path) here.searchParams.set("path", path);
  here.hash = "";
  history.replaceState(null, "", here);
}

function renderItems() {
  const exclusions = items.filter(isExclusion).length;
  const patterns = items.filter(isPattern).length - exclusions;
  const files = items.length - patterns - exclusions;
  const joined = [files && plural(files, "file"), patterns && plural(patterns, "pattern")].filter(Boolean).join(" and ");
  let total = "";
  if (previewed) {
    total = ` · ${plural(previewed.files, "file")}`;
    if (previewed.files > previewed.max_files) total += `, more than the ${previewed.max_files} this gateway joins`;
  }
  $("join-count").textContent =
    `To join: ${joined || "nothing yet"}` + (exclusions ? `, minus ${plural(exclusions, "exclusion")}` : "") + total;
  $("join-list").replaceChildren(
    ...items.map((item) => {
      const row = document.createElement("li");
      const remove = Object.assign(document.createElement("button"), {
        type: "button",
        textContent: "✕",
        title: "Remove",
        className: "remove",
      });
      remove.setAttribute("aria-label", `Remove ${item}`);
      remove.addEventListener("click", () => {
        items = items.filter((i) => i !== item);
        renderItems();
        remember();
      });
      // The whole path, wrapped after slashes where it is too long.
      const path = document.createElement("code");
      for (const [i, part] of item.split("/").entries()) {
        if (i) path.append("/", document.createElement("wbr"));
        path.append(part);
      }
      row.append(path);
      row.classList.toggle("excluded", isExclusion(item));
      const kind = isExclusion(item) ? "excluded" : isPattern(item) ? "pattern" : "";
      if (kind) row.append(Object.assign(document.createElement("small"), { textContent: kind }));
      const seen = preview.get(item);
      if (seen) row.append(Object.assign(document.createElement("span"), { className: "count", textContent: countOf(seen) }));
      // Copy, e.g. to paste into the field above and change a little.
      const copier = Object.assign(document.createElement("button"), {
        type: "button",
        textContent: "Copy",
        title: "Copy this path, e.g. to paste it into the field above and change it",
        className: "copy",
      });
      copier.setAttribute("aria-label", `Copy ${item}`);
      copier.addEventListener("click", () => copy(item, copier));
      row.append(copier, remove);
      if (seen?.problems?.length) {
        const why = seen.problems.map((p) => (p.file === item ? p.reason : `${p.file}: ${p.reason}`));
        row.append(Object.assign(document.createElement("p"), { className: "row-problem", textContent: why.join("; ") }));
      }
      if (seen?.groups || seen?.names) row.append(names(item, seen));
      return row;
    }),
  );
  $("joining").hidden = !items.length;
  suggestDims();
  askPreview();
}

// What the entries match, from the gateway (api/patterns), by entry: counts,
// problems, and per pattern its files by the name its first * matched.
let preview = new Map();
let previewed = null;
let previewAsked = "";
let previewTimer = 0;
function askPreview() {
  const body = JSON.stringify({ files: items.filter((l) => !isPattern(l)), patterns: items.filter(isPattern) });
  if (body === previewAsked) return;
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    previewAsked = body;
    let answer = null;
    if (items.length) {
      try {
        const response = await fetch(local("api/patterns"), {
          method: "POST",
          headers: { "content-type": "application/json" },
          body,
        });
        if (response.ok) answer = await response.json();
      } catch {
        // No counts then; joining still says what is wrong.
      }
    }
    if (body !== previewAsked) return;
    preview = new Map((answer?.entries ?? []).map((e) => [e.entry, e]));
    previewed = answer;
    renderItems();
  }, 300);
}

function countOf(seen) {
  if (seen.kind === "exclusion") return `−${plural(seen.files, "file")}`;
  if (seen.excluded) return `${seen.files - seen.excluded} of ${plural(seen.files, "file")}`;
  return plural(seen.files, "file");
}

// The exclusion that leaves out one name a pattern's first * matched:
// the pattern with that component replaced by the name.
function exclusionFor(pattern, name) {
  const parts = pattern.split("/");
  const level = parts.findIndex((p) => /[*?[{]/.test(p));
  if (level < 0) return null;
  parts[level] = name.replace(/[[*?]/g, (c) => `[${c}]`);
  return "!" + parts.join("/");
}

// Patterns whose folded list of names is open, and what their filters hold,
// so that a new answer from the gateway keeps them as they were.
const opened = new Set();
const filters = new Map();
// More names than this are folded away, with a filter.
const FOLD = 30;

// What a pattern's first * matched: a few names as buttons; many folded
// under "Choose among N", with a filter; too many only counted.
function names(pattern, seen) {
  const parts = pattern.split("/");
  const level = parts.findIndex((p) => /[*?[{]/.test(p));
  const what = level >= 0 && level < parts.length - 1 ? "directories" : "names";
  if (!seen.groups) {
    return Object.assign(document.createElement("p"), {
      className: "row-note",
      textContent: `${seen.names} ${what} at the first *: too many to list`,
    });
  }
  const list = chips(pattern, seen.groups);
  if (seen.groups.length <= FOLD) return list;
  const fold = Object.assign(document.createElement("details"), { className: "names" });
  fold.open = opened.has(pattern);
  fold.addEventListener("toggle", () => (fold.open ? opened.add(pattern) : opened.delete(pattern)));
  const out = seen.groups.filter((g) => g.excluded === g.files).length;
  const summary = document.createElement("summary");
  summary.textContent = `Choose among ${seen.groups.length} ${what}` + (out ? ` (${out} left out)` : "");
  const filter = Object.assign(document.createElement("input"), {
    type: "search",
    placeholder: "Filter, e.g. cl",
    value: filters.get(pattern) ?? "",
  });
  filter.setAttribute("aria-label", `Filter the ${what}`);
  const apply = () => {
    filters.set(pattern, filter.value);
    const text = filter.value.trim().toLowerCase();
    for (const chip of list.children) chip.hidden = Boolean(text) && !chip.dataset.name.toLowerCase().includes(text);
  };
  filter.addEventListener("input", apply);
  // Enter in the filter neither joins nor adds anything.
  filter.addEventListener("keydown", (event) => {
    if (event.key === "Enter") event.preventDefault();
  });
  apply();
  fold.append(summary, filter, list);
  return fold;
}

// A pattern's names as buttons: click one to leave it out, again to put it back.
function chips(pattern, groups) {
  const box = Object.assign(document.createElement("div"), { className: "chips" });
  for (const group of groups) {
    const kept = group.files - group.excluded;
    const chip = Object.assign(document.createElement("button"), {
      type: "button",
      textContent: `${group.name} ${group.excluded && kept ? `${kept}/${group.files}` : group.files}`,
    });
    chip.dataset.name = group.name;
    if (group.excluded === group.files) chip.classList.add("off");
    else if (group.excluded) chip.classList.add("partial");
    chip.title = !group.excluded
      ? `Leave out ${group.name} (${plural(group.files, "file")})`
      : `Left out by ${group.excluded_by.join(", ")}`;
    chip.addEventListener("click", () => toggle(pattern, group));
    box.append(chip);
  }
  return box;
}

function toggle(pattern, group) {
  const exclusion = exclusionFor(pattern, group.name);
  if (!exclusion) return;
  if (!group.excluded) {
    if (!items.includes(exclusion)) items.push(exclusion);
  } else if (group.excluded === group.files && group.excluded_by.length === 1 && group.excluded_by[0] === exclusion) {
    items = items.filter((i) => i !== exclusion);
  } else {
    const which = group.excluded_by.join(", ");
    status(`${group.excluded} of ${plural(group.files, "file")} of ${group.name} are left out by ${which}; remove ${group.excluded_by.length > 1 ? "those entries" : "that entry"} to put them back.`);
    return;
  }
  status("");
  renderItems();
  remember();
}

// Add what the field holds (one or more lines); false if it was not added.
function add(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim().replace(/(.)\/+$/, "$1")).filter(Boolean);
  if (!lines.length) return false;
  const relative = lines.find((l) => !isAbsolute(l));
  if (relative) {
    status(`Enter an absolute path, starting with / (or !/ to leave files out): ${relative}`, true);
    return false;
  }
  for (const line of lines) if (!items.includes(line)) items.push(line);
  status("");
  renderItems();
  remember();
  $("path").value = "";
  updateField();
  $("path").focus();
  return true;
}

// A pattern cannot be inspected on its own: Enter adds it instead.
function updateField() {
  $("go").disabled = isPattern($("path").value);
}

// "Join along" suggests the dimensions of the first file in the list.
let dimsOf = null;
async function suggestDims() {
  const first = items.find((l) => !isPattern(l));
  if (!first || first === dimsOf) return;
  dimsOf = first;
  try {
    const store = await resolve(first);
    const meta = await fetch(local(store.python) + "/.zmetadata").then((r) => r.json());
    const dims = new Set(["time"]);
    for (const [key, doc] of Object.entries(meta.metadata || {})) {
      if (key.endsWith("/.zattrs")) for (const d of doc._ARRAY_DIMENSIONS || []) dims.add(d);
    }
    if (dimsOf !== first) return;
    $("dims").replaceChildren(...[...dims].map((d) => Object.assign(document.createElement("option"), { value: d })));
  } catch {
    // Only suggestions; the gateway checks the dimension when joining.
  }
}

function progress(read, total) {
  $("bar").style.width = `${total ? (100 * read) / total : 0}%`;
  $("progress-text").textContent = read
    ? `Reading headers: ${read} of ${plural(total, "file")}`
    : `${plural(total, "file")} to read; waiting for a free slot…`;
  $("progress").hidden = false;
}

// The directory all `paths` share, to show them shorter.
function commonDir(paths) {
  const parts = paths.map((p) => p.split("/").slice(0, -1));
  if (!parts.length) return "";
  let n = 0;
  while (parts.every((p) => n < p.length && p[n] === parts[0][n])) n++;
  return n > 1 ? `${parts[0].slice(0, n).join("/")}/` : "";
}

// Every problem the gateway reported, one row each.
/// `more`: problems the gateway found but left out of `errors`.
function showProblems(title, errors, more = 0) {
  const files = errors.map((e) => e.file).filter(Boolean);
  const dir = commonDir([...files, ...items]);
  const short = (text) => (dir ? text.split(dir).join("") : text);
  $("problems-title").textContent = title;
  $("problems-base").replaceChildren();
  if (dir) $("problems-base").append("Paths below are relative to ", Object.assign(document.createElement("code"), { textContent: dir }));
  $("problems-rows").replaceChildren(
    ...errors.map((e) => {
      const row = document.createElement("tr");
      row.append(
        Object.assign(document.createElement("td"), { textContent: e.file ? short(e.file) : "all files" }),
        Object.assign(document.createElement("td"), { textContent: short(e.reason) }),
      );
      return row;
    }),
  );
  $("problems-more").hidden = !more;
  $("problems-more").textContent = more
    ? `And ${plural(more, "more problem")} the gateway did not list. Fixing the ones above often fixes them too.`
    : "";
  $("problems").hidden = false;
  status("");
}

/// "3 of 2016 files cannot be joined along time", counting the files named.
function failedTitle(errors, more, total, concat) {
  const named = new Set(errors.map((e) => e.file).filter(Boolean)).size;
  if (!named) return `${plural(total, "file")} cannot be joined along ${concat}`;
  const lead = more && named < total ? "At least " : "";
  return `${lead}${named} of ${plural(total, "file")} cannot be joined along ${concat}`;
}

const REFUSED = {
  400: "Some files or patterns are not there",
  403: "Some files or patterns are outside the directories the gateway serves",
};

async function join() {
  const ticket = ++current;
  reset();
  if (!items.length) return;
  const concat = $("concat").value.trim() || "time";

  status("Asking the gateway…");
  $("join-go").disabled = true;
  const started = performance.now();
  try {
    let response = await post("api/aggregates", {
      files: items.filter((l) => !isPattern(l)),
      patterns: items.filter(isPattern),
      concat_dim: concat,
    });
    if (!response.ok) {
      const body = await response.clone().json().catch(() => null);
      if (body?.errors?.length) return showProblems(REFUSED[response.status] || body.error, body.errors, body.more_errors);
      if (response.status === 413) return status(`Too many files: ${body?.error ?? ""}`, true);
      if (response.status === 501) return status("This gateway does not join files: its config has no [aggregates] directory.", true);
      throw await failure(response, "Joining");
    }
    let state = await response.json();
    status("");
    while (state.status === "building") {
      progress(state.files_read, state.files);
      await sleep(700);
      if (ticket !== current) return;
      response = await fetch(local(state.status_url));
      if (!response.ok) throw await failure(response, "Asking how the join is going");
      state = await response.json();
    }
    $("progress").hidden = true;
    if (ticket !== current) return;
    if (state.status === "failed") {
      return showProblems(failedTitle(state.errors, state.more_errors, state.files, concat), state.errors, state.more_errors);
    }
    const store = await resolveJoined(state);
    if (ticket !== current) return;
    await showStore(store, {
      title: `${plural(state.files, "file")} joined along ${concat}`,
      timing: `ready in ${formatTime(performance.now() - started)}`,
      joined: state,
    });
  } catch (e) {
    $("progress").hidden = true;
    if (ticket === current) status(e instanceof GatewayError ? e.message : `Request failed: ${e.message}`, true);
  } finally {
    $("join-go").disabled = false;
  }
}

for (const button of document.querySelectorAll("[data-copy]")) {
  button.addEventListener("click", () => copy($(button.dataset.copy).textContent, button));
}

// Enter inspects a file and adds a pattern.
$("open").addEventListener("submit", (event) => {
  event.preventDefault();
  const value = $("path").value;
  if (isPattern(value)) add(value);
  else open(value);
});
$("add").addEventListener("click", () => {
  if (!add($("path").value)) $("path").focus();
});
$("exclude").addEventListener("click", () => {
  const lines = $("path").value.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!add(lines.map((l) => (isExclusion(l) ? l : `!${l}`)).join("\n"))) $("path").focus();
});
$("path").addEventListener("input", updateField);
// With Inspect off, the browser no longer submits on Enter: add directly.
$("path").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && isPattern($("path").value)) {
    event.preventDefault();
    add($("path").value);
  }
});
// Several lines pasted at once (from ls, find, a search) are added as they are.
$("path").addEventListener("paste", (event) => {
  const text = event.clipboardData?.getData("text") ?? "";
  if (/\n./.test(text.trim())) {
    event.preventDefault();
    add(text);
  }
});
$("join").addEventListener("submit", (event) => {
  event.preventDefault();
  join();
});
$("clear").addEventListener("click", () => {
  items = [];
  renderItems();
  remember();
  $("path").focus();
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
      updateField();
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

const params = new URLSearchParams(location.search);
items = [...new Set(params.getAll("join").filter(isAbsolute))];
renderItems();
const initial = params.get("path");
if (initial) {
  $("path").value = initial;
  updateField();
  open(initial);
} else {
  $("path").focus();
}
