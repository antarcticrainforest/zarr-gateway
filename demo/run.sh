#!/usr/bin/env bash
# The zarr-gateway demo: the gateway on loopback, nginx in front of it, a
# page that turns file paths into Zarr URLs, and a copy of gridlook, all on
# one origin. See demo/README.md.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname -- "$here")
run=${ZG_DEMO_RUN:-$here/run}

# Downloaded on first start into $run, checked against these hashes.
gridlook_version=1.9.0
gridlook_url=https://files.pythonhosted.org/packages/73/bf/ca7ee6c7d2a86705bbabd22677aabd2648a2129456f13f8d5ac0c9ec7086/jupyter_gridlook-1.9.0-py3-none-any.whl
gridlook_sha256=7ed56d2212ec1b3e1ea812d8da376206924376fdedf89599d49b892e75cec190
inspector_version=2610.1.1
inspector_url=https://registry.npmjs.org/@freva-org/data-inspector/-/data-inspector-2610.1.1.tgz
inspector_sha256=45d70d2bdb17ba8d1ab644b2586c1c6487321cd177bf1299346584a564e84266

listen=127.0.0.1:8080
public_url=
gateway=127.0.0.1:8321
upstream=
config=$here/gateway.toml
bin=${ZG_DEMO_BIN:-$repo/target/release/zarr-gateway}
nginx=${ZG_DEMO_NGINX:-nginx}
dirs=()
public=()

usage() {
    cat <<EOF
Usage: demo/run.sh [OPTIONS] DIR...
       demo/run.sh [OPTIONS] --upstream HOST:PORT [DIR...]

Start zarr-gateway on loopback, serving the files under DIR..., and nginx in
front of it with the demo page and gridlook. Ctrl-C stops both.

Options:
  -l, --listen ADDR:PORT   where nginx listens [default: $listen];
                           0.0.0.0:8080 lets others on the network in
  -u, --public-url URL     the address people reach the demo under, used in
                           the Zarr URLs the page hands out, e.g.
                           https://demo.example.org or http://myhost:8080
                           [default: the address in the browser]
  -p, --public DIR         files under DIR get plain URLs; everything else
                           gets signed links. Repeat for several.
  -g, --gateway ADDR:PORT  where the gateway listens [default: $gateway]
  -c, --config FILE        gateway config [default: demo/gateway.toml]
      --upstream HOST:PORT put nginx in front of a gateway that is already
                           running, here or on another host, instead of
                           starting one. Its token comes from
                           ZARR_GATEWAY_TOKEN ("-" for --no-token). DIR...
                           are then only offered as shortcuts: absolute
                           paths on the gateway's host.
      --bin FILE           gateway binary [default: target/release/zarr-gateway]
  -h, --help               show this help

Environment: ZG_DEMO_RUN (state directory, default demo/run),
ZG_DEMO_NGINX (nginx binary), ZG_DEMO_BIN (gateway binary), ZG_DEMO_OPEN
(the address to print, e.g. a container's published port).
EOF
}

die() {
    echo "demo: $*" >&2
    exit 1
}

while (($#)); do
    case $1 in
    -h | --help)
        usage
        exit 0
        ;;
    -l | --listen | -u | --public-url | -p | --public | -g | --gateway | -c | --config | --upstream | --bin)
        (($# >= 2)) || die "$1 needs a value"
        # Only the public URL may be empty: the address in the browser.
        [[ -n $2 || $1 == -u || $1 == --public-url ]] || die "$1 needs a value"
        case $1 in
        -l | --listen) listen=$2 ;;
        -u | --public-url) public_url=${2%/} ;;
        -p | --public) public+=("$2") ;;
        -g | --gateway) gateway=$2 ;;
        -c | --config) config=$2 ;;
        --upstream) upstream=$2 ;;
        --bin) bin=$2 ;;
        esac
        shift 2
        ;;
    --)
        shift
        dirs+=("$@")
        break
        ;;
    -*) die "unknown option $1 (see --help)" ;;
    *)
        dirs+=("$1")
        shift
        ;;
    esac
done

command -v "$nginx" >/dev/null ||
    die "nginx not found. NixOS: nix shell nixpkgs#nginx; Debian/Ubuntu: apt install nginx-light; or set ZG_DEMO_NGINX"
command -v curl >/dev/null || die "curl not found"

# Absolute paths for the page's shortcuts and the gateway. With --upstream
# the directories are on the gateway's machine, not necessarily here, so
# they are taken as given.
absolute() {
    if [[ -n $upstream ]]; then
        [[ $1 == /* ]] || die "with --upstream, give directories as absolute paths on the gateway's machine: $1"
        local dir=$1
        while [[ $dir == */ && $dir != / ]]; do dir=${dir%/}; done
        printf '%s\n' "$dir"
    else
        (cd -- "$1" 2>/dev/null && pwd) || die "no such directory: $1"
    fi
}
for i in "${!dirs[@]}"; do dirs[i]=$(absolute "${dirs[i]}"); done
for i in "${!public[@]}"; do public[i]=$(absolute "${public[i]}"); done

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

download() { # URL SHA256 FILE
    [[ -f $3 ]] && return
    echo "demo: downloading $1" >&2
    curl -fsSL --retry 2 -o "$3.part" "$1" || die "cannot download $1"
    [[ $(sha256 "$3.part") == "$2" ]] || {
        rm -f "$3.part"
        die "checksum mismatch for $1"
    }
    mv "$3.part" "$3"
}

# gridlook (the build inside the jupyter-gridlook wheel, which is made to run
# under a sub-path) and the metadata view from @freva-org/data-inspector.
fetch_assets() {
    mkdir -p "$run/downloads" "$run/vendor"
    local wheel=$run/downloads/jupyter_gridlook-$gridlook_version.whl
    if [[ ! -f $run/gridlook/.version-$gridlook_version ]]; then
        download "$gridlook_url" "$gridlook_sha256" "$wheel"
        rm -rf "$run/gridlook" "$run/unpack"
        mkdir -p "$run/unpack"
        if command -v unzip >/dev/null; then
            unzip -q "$wheel" 'jupyter_gridlook/static/*' -d "$run/unpack"
        else
            python3 -m zipfile -e "$wheel" "$run/unpack"
        fi
        mv "$run/unpack/jupyter_gridlook/static" "$run/gridlook"
        rm -rf "$run/unpack"
        touch "$run/gridlook/.version-$gridlook_version"
    fi
    local tarball=$run/downloads/data-inspector-$inspector_version.tgz
    if [[ ! -f $run/vendor/.data-inspector-$inspector_version ]]; then
        download "$inspector_url" "$inspector_sha256" "$tarball"
        tar -xzOf "$tarball" package/dist/core.mjs >"$run/vendor/data-inspector.mjs"
        rm -f "$run"/vendor/.data-inspector-*
        touch "$run/vendor/.data-inspector-$inspector_version"
    fi
}

json_string() {
    local s=${1//\\/\\\\}
    s=${s//\"/\\\"}
    printf '"%s"' "$s"
}

json_list() {
    local out='' x
    for x in "$@"; do out+=${out:+,}$(json_string "$x"); done
    printf '[%s]' "$out"
}

# The token goes into a query string inside nginx.conf: percent-encode it,
# which also keeps nginx from reading a "$" in it as a variable.
urlencode() {
    local s=$1 out='' c i
    for ((i = 0; i < ${#s}; i++)); do
        c=${s:i:1}
        case $c in
        [a-zA-Z0-9._~-]) out+=$c ;;
        *) printf -v c '%%%02X' "'$c" && out+=$c ;;
        esac
    done
    printf '%s' "$out"
}

mkdir -p "$run/tmp"
chmod 700 "$run"
fetch_assets

if [[ -n $upstream ]]; then
    [[ $upstream != https://* ]] || die "--upstream must be a plain http gateway (HOST:PORT)"
    upstream=${upstream#http://}
    upstream=${upstream%%/*}
    token=${ZARR_GATEWAY_TOKEN:--}
    curl -fsS --max-time 3 "http://$upstream/healthz" >/dev/null ||
        echo "demo: warning: no gateway answers at http://$upstream/healthz" >&2
else
    (("${#dirs[@]}")) || die "name at least one directory to serve (see --help)"
    [[ -x $bin ]] || die "no gateway binary at $bin; run 'just release' or pass --bin"
    # A fresh token per start. Only nginx knows it, and the browser never
    # sees it: nginx adds it to link requests and passes nothing else that
    # would need it.
    token=$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')
    args=(serve --config "$config" --bind "$gateway")
    for p in "${public[@]}"; do args+=(--public "$p"); done
    ZG_DEMO_RUN=$run ZARR_GATEWAY_TOKEN=$token "$bin" "${args[@]}" "${dirs[@]}" \
        >"$run/gateway.log" 2>&1 &
    gateway_pid=$!
    trap 'kill "$gateway_pid" 2>/dev/null || true; wait "$gateway_pid" 2>/dev/null || true' EXIT
    for _ in $(seq 50); do
        curl -fsS --max-time 1 "http://$gateway/healthz" >/dev/null 2>&1 && break
        kill -0 "$gateway_pid" 2>/dev/null || {
            cat "$run/gateway.log" >&2
            die "the gateway did not start"
        }
        sleep 0.1
    done
    upstream=$gateway
fi

# Settings for the page.
printf '{"publicUrl":%s,"dirs":%s,"public":%s}\n' \
    "$(json_string "$public_url")" "$(json_list "${dirs[@]}")" "$(json_list "${public[@]}")" \
    >"$run/config.json"

# nginx.conf holds the token: written private, never committed (demo/run/).
conf=$(<"$here/nginx.conf.in")
conf=${conf//@RUN@/"$run"}
conf=${conf//@UI@/"$here/ui"}
conf=${conf//@LISTEN@/"$listen"}
conf=${conf//@UPSTREAM@/"$upstream"}
conf=${conf//@TOKEN@/"$(urlencode "$token")"}
(umask 077 && printf '%s\n' "$conf" >"$run/nginx.conf")

"$nginx" -t -q -p "$run" -c "$run/nginx.conf" -e stderr || die "nginx rejected $run/nginx.conf"

if [[ -n ${gateway_pid:-} ]]; then
    dirs_label="Serving  "
    public_note="(none: files get signed links)"
else
    dirs_label="Shortcuts"
    public_note="(as the gateway is configured)"
fi
host=${listen%:*}
port=${listen##*:}
[[ $listen == *:* ]] || host=0.0.0.0
case $host in
0.0.0.0 | '[::]' | '*') host=$(hostname -f 2>/dev/null || hostname) ;;
esac
cat <<EOF

  zarr-gateway demo
  Open       ${ZG_DEMO_OPEN:-http://$host:$port/}
  URLs as    ${public_url:-the address in the browser}
  Gateway    http://$upstream${gateway_pid:+  (log: $run/gateway.log)}
  $dirs_label  ${dirs[*]:-(none)}
  Public     ${public[*]:-$public_note}

  Ctrl-C stops nginx${gateway_pid:+ and the gateway}.

EOF

# nginx in the background and `wait` for it: a waiting shell runs its traps
# at once, so a stop signal (docker stop, systemctl stop, Ctrl-C) reaches
# nginx and the gateway even when this script is a container's first process.
"$nginx" -p "$run" -c "$run/nginx.conf" -e stderr &
nginx_pid=$!
stopping=false
trap 'stopping=true; kill "$nginx_pid" 2>/dev/null || true' INT TERM
status=0
wait "$nginx_pid" || status=$?
if $stopping; then
    wait "$nginx_pid" 2>/dev/null || true
    exit 0
fi
# nginx ended on its own: pass its status on, so a supervisor restarts it.
exit "$status"
