//! HTTP server of zarr-gateway, local mode.
//!
//! Serves every netCDF/HDF5/GRIB file under one root directory as a Zarr v2
//! store:
//!
//! ```text
//! GET /                                   portal (needs ?token=...)
//! GET /api/datasets?token=...             files found under the root
//! GET /z/{token}/{profile}/{id}/{key}     Zarr v2 keys of one file
//! GET /healthz
//! ```
//!
//! `{id}` is the file's path relative to the root, base64url-encoded, and
//! `{profile}` is `python` or `browser`. The token sits in the path rather
//! than a query string because Zarr clients append keys to the base URL.

mod cache;
mod portal;

use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde_json::{Value, json};
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;
use zarr_gateway_core::Profile;
use zarr_gateway_core::zarr_v2::encode_chunk;

pub use cache::DatasetCache;

/// Path segment used in place of the token when the server runs without one.
pub const NO_TOKEN: &str = "-";

/// Most files listed by `/api/datasets`.
const MAX_LISTED: usize = 10_000;

#[derive(Clone, Debug)]
pub struct Config {
    /// Directory whose files are served; canonicalised on start.
    pub root: PathBuf,
    /// Access token; `None` only when bound to loopback.
    pub token: Option<String>,
}

struct AppState {
    root: PathBuf,
    token: Option<String>,
    cache: DatasetCache,
}

/// Build the router for `config`.
pub fn router(config: Config) -> anyhow::Result<Router> {
    let root = config.root.canonicalize()?;
    anyhow::ensure!(root.is_dir(), "{} is not a directory", root.display());
    let state = Arc::new(AppState {
        root,
        token: config.token,
        cache: DatasetCache::default(),
    });
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::HEAD, Method::OPTIONS])
        .allow_headers(Any)
        .allow_private_network(true)
        .expose_headers([header::ETAG, header::CONTENT_LENGTH]);
    Ok(Router::new()
        .route("/", get(portal_page))
        .route("/healthz", get(|| async { "ok" }))
        .route("/api/datasets", get(list_datasets))
        .route("/z/{token}/{profile}/{id}", get(zarr_root))
        .route("/z/{token}/{profile}/{id}/", get(zarr_root))
        .route("/z/{token}/{profile}/{id}/{*key}", get(zarr_key))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state))
}

/// Serve until Ctrl-C.
pub async fn serve(config: Config, listener: tokio::net::TcpListener) -> anyhow::Result<()> {
    let app = router(config)?;
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await?;
    Ok(())
}

/// Encode a path relative to the root as a dataset id.
pub fn dataset_id(relative: &Path) -> String {
    URL_SAFE_NO_PAD.encode(relative.to_string_lossy().as_bytes())
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

impl AppState {
    fn token_ok(&self, given: Option<&str>) -> bool {
        match (&self.token, given) {
            (None, Some(t)) => t == NO_TOKEN || t.is_empty(),
            (None, None) => true,
            (Some(expected), Some(t)) => constant_time_eq(expected, t),
            (Some(_), None) => false,
        }
    }

    /// Map a dataset id to a file under the root, refusing anything that
    /// leaves it (`..`, absolute paths, symlinks pointing outside).
    fn resolve(&self, id: &str) -> Result<PathBuf, (StatusCode, String)> {
        let not_found = || (StatusCode::NOT_FOUND, "no such dataset".to_string());
        let bytes = URL_SAFE_NO_PAD.decode(id).map_err(|_| not_found())?;
        let relative = String::from_utf8(bytes).map_err(|_| not_found())?;
        let relative = Path::new(&relative);
        if relative.as_os_str().is_empty()
            || relative
                .components()
                .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err((StatusCode::FORBIDDEN, "path outside the served root".into()));
        }
        let full = self
            .root
            .join(relative)
            .canonicalize()
            .map_err(|_| not_found())?;
        if !full.starts_with(&self.root) {
            return Err((StatusCode::FORBIDDEN, "path outside the served root".into()));
        }
        if !full.is_file() {
            return Err(not_found());
        }
        Ok(full)
    }
}

async fn portal_page(
    State(state): State<Arc<AppState>>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Response {
    if !state.token_ok(query.get("token").map(String::as_str)) {
        return (
            StatusCode::UNAUTHORIZED,
            Html("<p>Missing or wrong token. Use the URL printed by <code>zarr-gateway serve</code>.</p>"),
        )
            .into_response();
    }
    Html(portal::PAGE).into_response()
}

async fn list_datasets(
    State(state): State<Arc<AppState>>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Response {
    if !state.token_ok(query.get("token").map(String::as_str)) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let root = state.root.clone();
    let listing = tokio::task::spawn_blocking(move || {
        let mut out = Vec::new();
        let mut truncated = false;
        for entry in walkdir::WalkDir::new(&root)
            .follow_links(false)
            .sort_by_file_name()
            .into_iter()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file())
        {
            if out.len() >= MAX_LISTED {
                truncated = true;
                break;
            }
            let Ok(Some(format)) = zarr_gateway_formats::sniff(entry.path()) else {
                continue;
            };
            let relative = entry.path().strip_prefix(&root).unwrap_or(entry.path());
            out.push(json!({
                "id": dataset_id(relative),
                "path": relative.to_string_lossy(),
                "format": format.as_str(),
                "size": entry.metadata().map(|m| m.len()).unwrap_or(0),
            }));
        }
        json!({"root": root.to_string_lossy(), "datasets": out, "truncated": truncated})
    })
    .await;
    match listing {
        Ok(v) => Json(v).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

async fn zarr_root(
    State(state): State<Arc<AppState>>,
    UrlPath((token, profile, id)): UrlPath<(String, String, String)>,
    method: Method,
    headers: HeaderMap,
) -> Response {
    zarr(
        state,
        token,
        profile,
        id,
        ".zmetadata".to_string(),
        method,
        headers,
    )
    .await
}

async fn zarr_key(
    State(state): State<Arc<AppState>>,
    UrlPath((token, profile, id, key)): UrlPath<(String, String, String, String)>,
    method: Method,
    headers: HeaderMap,
) -> Response {
    zarr(state, token, profile, id, key, method, headers).await
}

/// A served body: bytes, content type, ETag, and whether it is a chunk.
struct Served {
    body: Vec<u8>,
    content_type: &'static str,
    etag: String,
    is_chunk: bool,
}

type Lookup = Result<Option<Served>, (StatusCode, String)>;

fn error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, msg.into()).into_response()
}

async fn zarr(
    state: Arc<AppState>,
    token: String,
    profile: String,
    id: String,
    key: String,
    method: Method,
    headers: HeaderMap,
) -> Response {
    if !state.token_ok(Some(&token)) {
        return error(StatusCode::UNAUTHORIZED, "missing or wrong token");
    }
    let Ok(profile) = profile.parse::<Profile>() else {
        return error(
            StatusCode::NOT_FOUND,
            "profile must be 'python' or 'browser'",
        );
    };
    let path = match state.resolve(&id) {
        Ok(p) => p,
        Err((status, msg)) => return error(status, msg),
    };
    let state2 = state.clone();
    let result = tokio::task::spawn_blocking(move || -> Lookup {
        let loaded = state2
            .cache
            .get(&path)
            .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
        let view = loaded.view(profile);
        let etag = format!("\"{}-{}-{}\"", loaded.identity.tag(), profile, key);
        if let Some(doc) = view.document(&key) {
            let body = serde_json::to_vec(&doc).unwrap_or_default();
            return Ok(Some(Served {
                body,
                content_type: "application/json",
                etag,
                is_chunk: false,
            }));
        }
        // Chunk key: "<array>/<chunk>".
        let Some((array_name, chunk_key)) = key.rsplit_once('/') else {
            return Ok(None);
        };
        let Some(array) = loaded.dataset.arrays.get(array_name) else {
            return Ok(None);
        };
        let Some(idx) = array.parse_chunk_key(chunk_key) else {
            return Ok(None);
        };
        let plan = &view.served[array_name];
        match encode_chunk(array, plan, &idx) {
            Ok(Some(body)) => Ok(Some(Served {
                body,
                content_type: "application/octet-stream",
                etag,
                is_chunk: true,
            })),
            Ok(None) => Ok(None),
            Err(e) => Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("{array_name}/{chunk_key}: {e}"),
            )),
        }
    })
    .await;
    let Served {
        body,
        content_type,
        etag,
        is_chunk,
    } = match result {
        Ok(Ok(Some(found))) => found,
        Ok(Ok(None)) => return error(StatusCode::NOT_FOUND, "no such key"),
        Ok(Err((status, msg))) => {
            tracing::warn!("{msg}");
            return error(status, msg);
        }
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    if headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == etag)
    {
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header(header::ETAG, etag)
            .body(Body::empty())
            .unwrap();
    }
    let cache_control = if is_chunk {
        "private, max-age=600"
    } else {
        "private, max-age=60"
    };
    let len = body.len();
    let mut response = if method == Method::HEAD {
        Response::new(Body::empty())
    } else {
        Response::new(Body::from(body))
    };
    let h = response.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    h.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(cache_control),
    );
    h.insert(header::CONTENT_LENGTH, HeaderValue::from(len));
    if let Ok(v) = HeaderValue::from_str(&etag) {
        h.insert(header::ETAG, v);
    }
    response
}

/// JSON summary of how a dataset is served, used by `inspect --json`.
pub fn describe(dataset: &zarr_gateway_core::Dataset) -> Value {
    let arrays: Vec<Value> = dataset
        .arrays
        .values()
        .map(|a| {
            let plans: serde_json::Map<String, Value> = Profile::ALL
                .iter()
                .map(|p| {
                    let plan = p.plan(a);
                    (
                        p.as_str().to_string(),
                        json!({
                            "mode": plan.mode.as_str(),
                            "encoding": plan.encoding.describe(),
                            "dtype": plan.dtype.zarr_v2(),
                        }),
                    )
                })
                .collect();
            json!({
                "name": a.name,
                "dims": a.dims,
                "shape": a.shape,
                "chunks": a.chunks,
                "dtype": a.dtype.zarr_v2(),
                "chunks_total": a.num_chunks(),
                "stored": a.source.native_encoding().map(|e| e.describe()),
                "source": a.source.describe(),
                "served": plans,
            })
        })
        .collect();
    json!({
        "format": dataset.format,
        "attrs": dataset.attrs,
        "arrays": arrays,
        "warnings": dataset.warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(root: &Path, token: Option<&str>) -> AppState {
        AppState {
            root: root.canonicalize().unwrap(),
            token: token.map(str::to_string),
            cache: DatasetCache::default(),
        }
    }

    #[test]
    fn tokens() {
        let dir = tempfile::tempdir().unwrap();
        let with = state(dir.path(), Some("secret"));
        assert!(with.token_ok(Some("secret")));
        assert!(!with.token_ok(Some("secreT")));
        assert!(!with.token_ok(Some(NO_TOKEN)));
        assert!(!with.token_ok(None));
        let without = state(dir.path(), None);
        assert!(without.token_ok(Some(NO_TOKEN)));
        assert!(!without.token_ok(Some("anything")));
    }

    #[test]
    fn resolve_stays_inside_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("root");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/a.nc"), b"CDF\x01").unwrap();
        std::fs::write(dir.path().join("outside.nc"), b"CDF\x01").unwrap();
        std::os::unix::fs::symlink(dir.path().join("outside.nc"), root.join("link.nc")).unwrap();
        let s = state(&root, None);
        let id = |p: &str| dataset_id(Path::new(p));
        assert!(s.resolve(&id("sub/a.nc")).is_ok());
        assert!(s.resolve(&id("./sub/a.nc")).is_ok());
        assert_eq!(
            s.resolve(&id("../outside.nc")).unwrap_err().0,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            s.resolve(&id("/etc/passwd")).unwrap_err().0,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            s.resolve(&id("link.nc")).unwrap_err().0,
            StatusCode::FORBIDDEN
        );
        assert_eq!(s.resolve(&id("sub")).unwrap_err().0, StatusCode::NOT_FOUND);
        assert_eq!(
            s.resolve(&id("missing.nc")).unwrap_err().0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(s.resolve("%%%").unwrap_err().0, StatusCode::NOT_FOUND);
    }
}
