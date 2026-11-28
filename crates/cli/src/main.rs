//! `zarr-gateway`: serve netCDF, HDF5 and GRIB files as Zarr, on demand.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Context;
use clap::{Parser, Subcommand};
use zarr_gateway_core::Profile;

#[derive(Parser)]
#[command(name = "zarr-gateway", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve every supported file under DIR (local mode).
    Serve {
        /// Directory to serve.
        dir: PathBuf,
        /// Address to listen on. Port 0 picks a free port.
        #[arg(long, default_value = "127.0.0.1:8321", env = "ZARR_GATEWAY_BIND")]
        bind: SocketAddr,
        /// Access token (default: a random one is generated).
        #[arg(long, env = "ZARR_GATEWAY_TOKEN", conflicts_with = "no_token")]
        token: Option<String>,
        /// Run without a token. Only allowed on a loopback address.
        #[arg(long)]
        no_token: bool,
    },
    /// Show how files map to Zarr arrays and chunks.
    Inspect {
        /// Files to inspect.
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("ZARR_GATEWAY_LOG")
                .unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Serve {
            dir,
            bind,
            token,
            no_token,
        } => serve(dir, bind, token, no_token),
        Command::Inspect { files, json } => inspect(&files, json),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(2)
        }
    }
}

/// 128 random bits from the kernel's CSPRNG, hex-encoded.
fn random_token() -> anyhow::Result<String> {
    use std::io::Read;
    let mut buf = [0u8; 16];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .context("reading /dev/urandom")?;
    Ok(buf.iter().map(|b| format!("{b:02x}")).collect())
}

/// Startup guardrails for local mode. Refusing to start beats a warning in a
/// log nobody reads.
fn check_guardrails(bind: &SocketAddr, token: &Option<String>) -> anyhow::Result<()> {
    // SAFETY: geteuid has no preconditions.
    if unsafe { libc::geteuid() } == 0 {
        anyhow::bail!(
            "refusing to run as root: local mode serves whatever the current user can read. \
             Run it as a normal user."
        );
    }
    if token.is_none() && !bind.ip().is_loopback() {
        anyhow::bail!(
            "refusing to listen on {bind} without a token; drop --no-token or bind to 127.0.0.1"
        );
    }
    Ok(())
}

fn serve(
    dir: PathBuf,
    bind: SocketAddr,
    token: Option<String>,
    no_token: bool,
) -> anyhow::Result<()> {
    let token = match (no_token, token) {
        (true, _) => None,
        (false, Some(t)) => Some(t),
        (false, None) => Some(random_token()?),
    };
    check_guardrails(&bind, &token)?;
    let root = dir
        .canonicalize()
        .with_context(|| format!("cannot open {}", dir.display()))?;
    let runtime = tokio::runtime::Runtime::new()?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(bind)
            .await
            .with_context(|| format!("cannot listen on {bind}"))?;
        let addr = listener.local_addr()?;
        let host = if addr.ip().is_unspecified() {
            "127.0.0.1".to_string()
        } else {
            addr.ip().to_string()
        };
        let url_token = token
            .clone()
            .unwrap_or_else(|| zarr_gateway_server::NO_TOKEN.into());
        println!(
            "zarr-gateway {} serving {}",
            env!("CARGO_PKG_VERSION"),
            root.display()
        );
        println!("Portal:  http://{host}:{}/?token={url_token}", addr.port());
        println!(
            "Zarr:    http://{host}:{}/z/{url_token}/{{python|browser}}/{{dataset id}}",
            addr.port()
        );
        use std::io::Write;
        std::io::stdout().flush()?;
        zarr_gateway_server::serve(zarr_gateway_server::Config { root, token }, listener).await
    })
}

fn inspect(files: &[PathBuf], as_json: bool) -> anyhow::Result<()> {
    let mut reports = Vec::new();
    let mut failed = false;
    for path in files {
        match zarr_gateway_formats::open(path) {
            Ok(dataset) => {
                if as_json {
                    let mut v = zarr_gateway_server::describe(&dataset);
                    v["file"] = serde_json::Value::from(path.to_string_lossy());
                    reports.push(v);
                } else {
                    print_table(path, &dataset);
                }
            }
            Err(e) => {
                failed = true;
                if as_json {
                    reports.push(serde_json::json!({
                        "file": path.to_string_lossy(),
                        "error": e.to_string(),
                    }));
                } else {
                    eprintln!("{}: {e}", path.display());
                }
            }
        }
    }
    if as_json {
        println!("{}", serde_json::to_string_pretty(&reports)?);
    }
    if failed {
        anyhow::bail!("some files could not be opened");
    }
    Ok(())
}

fn print_table(path: &std::path::Path, dataset: &zarr_gateway_core::Dataset) {
    let dims = |v: &[u64]| {
        if v.is_empty() {
            "scalar".to_string()
        } else {
            v.iter().map(u64::to_string).collect::<Vec<_>>().join("x")
        }
    };
    println!("{}  ({})", path.display(), dataset.format);
    let mut rows = vec![[
        "array".to_string(),
        "dims".to_string(),
        "shape".to_string(),
        "chunks".to_string(),
        "dtype".to_string(),
        "stored as".to_string(),
        "python".to_string(),
        "browser".to_string(),
    ]];
    for a in dataset.arrays.values() {
        let served = |p: Profile| {
            let plan = p.plan(a);
            match plan.mode {
                zarr_gateway_core::Mode::PassThrough => "pass-through".to_string(),
                zarr_gateway_core::Mode::Transcode => {
                    format!("transcode to {}", plan.encoding.describe())
                }
            }
        };
        rows.push([
            a.name.clone(),
            a.dims.join(","),
            dims(&a.shape),
            dims(&a.chunks),
            a.dtype.zarr_v2(),
            a.source
                .native_encoding()
                .map(|e| e.describe())
                .unwrap_or_else(|| "needs decoding".into()),
            served(Profile::Python),
            served(Profile::Browser),
        ]);
    }
    let widths: Vec<usize> = (0..8)
        .map(|i| rows.iter().map(|r| r[i].chars().count()).max().unwrap_or(0))
        .collect();
    for row in &rows {
        let line: Vec<String> = row
            .iter()
            .zip(&widths)
            .map(|(cell, w)| format!("{cell:<w$}"))
            .collect();
        println!("  {}", line.join("  ").trim_end());
    }
    for w in &dataset.warnings {
        println!("  warning: {w}");
    }
    println!();
}
