#!/bin/sh
# Faber installer.
#
# Installs one released binary under <prefix>/toolchains/<version>/bin/faber,
# atomically flips <prefix>/current -> toolchains/<version>, and keeps
# <prefix>/bin/faber pointing through faber-full so PATH stays unchanged.
# Versions sit side by side; `faber update` stages the next toolchain and flips
# `current` atomically, and `faber update --version <VERSION>` switches back.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/faberlang/faber/main/install.sh | sh
#   curl -fsSL .../install.sh | sh -s -- --version 1.37.0 --prefix "$HOME/.faber"
#
# The default version is the latest published release. Pass --version to
# install another one.

set -eu

DEFAULT_BASE_URL="https://github.com/faberlang/releases/releases/download"
PREFIX="${FABER_PREFIX:-${HOME:?HOME is not set}/.faber}"
VERSION="${FABER_VERSION:-}"
BASE_URL="${FABER_BASE_URL:-$DEFAULT_BASE_URL}"
INSTALL_DEVICE="${FABER_INSTALL_DEVICE:-1}"

usage() {
    cat <<'EOF'
usage: install.sh [--version VERSION] [--prefix DIR] [--base-url URL] [--no-device]

  --version VERSION  release to install (default: the latest release)
  --prefix DIR       install prefix (default: ~/.faber)
  --base-url URL     release asset base (default: the public release host)
  --no-device        install only the faber compiler binary (skip faber-device-runtime)

Installs <prefix>/toolchains/VERSION/bin/faber, atomically points <prefix>/current
at it, exposes <prefix>/bin/faber and <prefix>/bin/fsh, and installs the matching
faber-device-runtime plugin (and faber-emit-metal on macOS) when published.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version) VERSION="${2:?--version needs a value}"; shift 2 ;;
        --version=*) VERSION="${1#--version=}"; shift ;;
        --prefix) PREFIX="${2:?--prefix needs a value}"; shift 2 ;;
        --prefix=*) PREFIX="${1#--prefix=}"; shift ;;
        --base-url) BASE_URL="${2:?--base-url needs a value}"; shift 2 ;;
        --base-url=*) BASE_URL="${1#--base-url=}"; shift ;;
        --no-device) INSTALL_DEVICE=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

command -v curl >/dev/null 2>&1 || { echo "error: curl is required" >&2; exit 1; }
command -v tar >/dev/null 2>&1 || { echo "error: tar is required" >&2; exit 1; }

BASE_URL="${BASE_URL%/}"
if [ -z "$VERSION" ]; then
    # .../releases/download -> .../releases/latest, which redirects to the
    # newest release's tag page: .../releases/tag/faber-vX.Y.Z
    latest="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "${BASE_URL%/download}/latest")" || {
        echo "error: cannot find the latest release under ${BASE_URL%/download}; pass --version" >&2
        exit 1
    }
    VERSION="${latest##*/faber-v}"
fi
VERSION="${VERSION#v}"
case "$VERSION" in
    [0-9]*.[0-9]*.[0-9]*) ;;
    *) echo "error: --version must look like 1.37.0 (got ${VERSION})" >&2; exit 2 ;;
esac

case "$(uname -s):$(uname -m)" in
    Darwin:arm64) TRIPLE="aarch64-apple-darwin" ;;
    Linux:x86_64) TRIPLE="x86_64-unknown-linux-gnu" ;;
    *)
        echo "error: no published faber binary for $(uname -s) $(uname -m); releases support aarch64-apple-darwin and x86_64-unknown-linux-gnu" >&2
        exit 1
        ;;
esac

full="${PREFIX}/bin/faber-full"
if [ -e "$full" ] || [ -L "$full" ]; then
    if [ ! -L "$full" ] || [ "$(readlink "$full")" != "../current/bin/faber" ]; then # radix-self-contained: allow(relative symlink inside installed PREFIX)
        echo "error: refusing to replace $full" >&2
        exit 1
    fi
fi

archive="faber-v${VERSION}-${TRIPLE}.tar.gz"
url="${BASE_URL}/faber-v${VERSION}/${archive}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

TOOLCHAIN_DIR="${PREFIX}/toolchains/${VERSION}"

echo "faber install — ${VERSION} (${TRIPLE})"
echo "  toolchain: ${TOOLCHAIN_DIR}"
echo "  download:  ${url}"

curl -fsSL "$url" -o "${tmp}/${archive}"
curl -fsSL "${url}.sha256" -o "${tmp}/${archive}.sha256"

if command -v shasum >/dev/null 2>&1; then
    (cd "$tmp" && shasum -a 256 -c "${archive}.sha256")
elif command -v sha256sum >/dev/null 2>&1; then
    (cd "$tmp" && sha256sum -c "${archive}.sha256")
else
    echo "error: shasum or sha256sum is required to verify the download" >&2
    exit 1
fi

mkdir -p "${TOOLCHAIN_DIR}/bin" "${PREFIX}/bin"
tar -xzf "${tmp}/${archive}" -C "$tmp"
mv "${tmp}/bin/faber" "${TOOLCHAIN_DIR}/bin/faber"
chmod 755 "${TOOLCHAIN_DIR}/bin/faber"
if [ -d "${tmp}/emitters" ]; then
    mkdir -p "${TOOLCHAIN_DIR}/emitters"
    for emitter in "${tmp}/emitters"/faber-emit-*; do
        [ -f "$emitter" ] || continue
        name="$(basename "$emitter")"
        mv "$emitter" "${TOOLCHAIN_DIR}/emitters/${name}"
        chmod 755 "${TOOLCHAIN_DIR}/emitters/${name}"
    done
fi

rm -f "${TOOLCHAIN_DIR}/bin/.fsh.link.tmp"
ln -s "faber" "${TOOLCHAIN_DIR}/bin/.fsh.link.tmp"
mv -f "${TOOLCHAIN_DIR}/bin/.fsh.link.tmp" "${TOOLCHAIN_DIR}/bin/fsh"

if [ "$INSTALL_DEVICE" = "1" ]; then
    default_prefix="${HOME}/.faber"
    if [ "$PREFIX" != "$default_prefix" ] || [ "$BASE_URL" != "$DEFAULT_BASE_URL" ]; then
        device_archive="faber-device-runtime-v${VERSION}-${TRIPLE}.tar.gz"
        device_url="${BASE_URL}/faber-device-runtime-v${VERSION}/${device_archive}"
        if curl -fsSL "$device_url" -o "${tmp}/${device_archive}" 2>/dev/null \
            && curl -fsSL "${device_url}.sha256" -o "${tmp}/${device_archive}.sha256" 2>/dev/null; then
            if command -v shasum >/dev/null 2>&1; then
                (cd "$tmp" && shasum -a 256 -c "${device_archive}.sha256")
            else
                (cd "$tmp" && sha256sum -c "${device_archive}.sha256")
            fi
            device_store="${PREFIX}/store/packages/faber-device-runtime-${VERSION}"
            mkdir -p "${device_store}" "${TOOLCHAIN_DIR}/devices"
            tar -xzf "${tmp}/${device_archive}" -C "$tmp" bin/faber-device-runtime
            mv "${tmp}/bin/faber-device-runtime" "${device_store}/faber-device-runtime"
            chmod 755 "${device_store}/faber-device-runtime"
            rm -f "${TOOLCHAIN_DIR}/devices/.faber-device-runtime.link.tmp"
            ln -s "../../../store/packages/faber-device-runtime-${VERSION}/faber-device-runtime" "${TOOLCHAIN_DIR}/devices/.faber-device-runtime.link.tmp" # radix-self-contained: allow(relative symlink inside installed PREFIX)
            mv -f "${TOOLCHAIN_DIR}/devices/.faber-device-runtime.link.tmp" "${TOOLCHAIN_DIR}/devices/faber-device-runtime"
            echo "device:    ${TOOLCHAIN_DIR}/devices/faber-device-runtime"
        else
            echo "note: no matching faber-device-runtime-v${VERSION} archive at ${BASE_URL}; skipping device runtime plugin" >&2
        fi
    fi
fi

# Atomically flip <prefix>/current -> toolchains/<version> and keep <prefix>/bin entrypoints stable.
rm -f "${PREFIX}/.current.link.tmp"
ln -s "toolchains/${VERSION}" "${PREFIX}/.current.link.tmp"
if mv --version >/dev/null 2>&1; then
    mv -fT "${PREFIX}/.current.link.tmp" "${PREFIX}/current"
else
    mv -fh "${PREFIX}/.current.link.tmp" "${PREFIX}/current"
fi

ln -s "../current/bin/faber" "${full}.tmp.$$" # radix-self-contained: allow(relative symlink inside installed PREFIX)
mv -f "${full}.tmp.$$" "$full"
case "$(readlink "${PREFIX}/bin/faber" 2>/dev/null || true)" in
    faber-bare|faber-thin) ;;
    *)
        ln -s faber-full "${PREFIX}/bin/.faber.link.$$"
        mv -f "${PREFIX}/bin/.faber.link.$$" "${PREFIX}/bin/faber"
        ;;
esac

if [ ! -e "${PREFIX}/bin/fsh" ] || [ -L "${PREFIX}/bin/fsh" ]; then
    rm -f "${PREFIX}/bin/.fsh.link.tmp"
    ln -s "../current/bin/fsh" "${PREFIX}/bin/.fsh.link.tmp" # radix-self-contained: allow(relative symlink inside installed PREFIX)
    mv -f "${PREFIX}/bin/.fsh.link.tmp" "${PREFIX}/bin/fsh"
fi

if [ "$INSTALL_DEVICE" = "1" ]; then
    default_prefix="${HOME}/.faber"
    if [ "$PREFIX" = "$default_prefix" ] && [ "$BASE_URL" = "$DEFAULT_BASE_URL" ]; then
        if "$full" library install @faberlang/faber-device-runtime; then
            echo "device:    ${TOOLCHAIN_DIR}/devices/faber-device-runtime"
        else
            echo "note: no compatible @faberlang/faber-device-runtime published for faber ${VERSION}; skipping device runtime plugin" >&2
        fi
        if [ "$TRIPLE" = "aarch64-apple-darwin" ] && [ ! -x "${TOOLCHAIN_DIR}/emitters/faber-emit-metal" ]; then
            if "$full" library install @faberlang/faber-emit-metal; then
                echo "emitter:   ${TOOLCHAIN_DIR}/emitters/faber-emit-metal"
            else
                echo "note: no compatible @faberlang/faber-emit-metal published for faber ${VERSION}; skipping Metal emitter plugin" >&2
            fi
        fi
    fi
fi

echo "installed ${TOOLCHAIN_DIR}/bin/faber"
echo "active:    ${PREFIX}/current -> toolchains/${VERSION}"
echo "binary:    ${PREFIX}/bin/faber -> $(readlink "${PREFIX}/bin/faber")"
echo "shell:     ${PREFIX}/bin/fsh -> ${PREFIX}/current/bin/fsh"
case ":${PATH}:" in
    *":${PREFIX}/bin:"*) ;;
    *) echo "add to PATH: export PATH=\"${PREFIX}/bin:\$PATH\"" ;;
esac
"$full" --version
