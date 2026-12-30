#!/bin/sh
# Install prebuilt bonnx (bonnx CLI, libbonnx.{so,dylib}, bonnx.h)
# from GitHub Releases with SHA-256 verification.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Ponraaj/bonnx/main/scripts/install.sh | sh
#
# Environment variables:
#   BONNX_VERSION      Release tag to install (default: latest)
#   BONNX_INSTALL_DIR  Destination prefix (default: $HOME/.local; bin/, lib/, include/)
#   BONNX_REPO         GitHub repo owner/name (default: Ponraaj/bonnx)
set -eu

REPO="${BONNX_REPO:-Ponraaj/bonnx}"
VERSION="${BONNX_VERSION:-latest}"
PREFIX="${BONNX_INSTALL_DIR:-$HOME/.local}"

platform="$(uname -sm)"
case "$platform" in
  "Linux x86_64")  target="linux-x86_64"; lib="libbonnx.so" ;;
  "Linux aarch64") target="linux-arm64";  lib="libbonnx.so" ;;
  "Darwin arm64")  target="macos-arm64";  lib="libbonnx.dylib" ;;
  *)
    echo "bonnx: no prebuilt release archive for $platform" >&2
    exit 1
    ;;
esac

if [ "$VERSION" = "latest" ]; then
  base="https://github.com/$REPO/releases/latest/download"
else
  case "$VERSION" in
    v*) tag="$VERSION" ;;
    *)  tag="v$VERSION" ;;
  esac
  base="https://github.com/$REPO/releases/download/$tag"
fi

archive="bonnx-$target.tar.gz"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/bonnx-install.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT INT TERM

echo "bonnx: downloading $archive ($VERSION)..."
curl -fsSL "$base/$archive" -o "$tmp/$archive"
curl -fsSL "$base/SHA256SUMS.txt" -o "$tmp/SHA256SUMS.txt"

(
  cd "$tmp"
  grep "  $archive\$" SHA256SUMS.txt > archive.sha256
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c archive.sha256
  else
    shasum -a 256 -c archive.sha256
  fi
)

mkdir -p "$tmp/extract" "$PREFIX/bin" "$PREFIX/lib" "$PREFIX/include"
tar -xzf "$tmp/$archive" -C "$tmp/extract"

install_dir="$tmp/extract"
if [ ! -f "$install_dir/bonnx" ] && [ -f "$install_dir/bonnx-$target/bonnx" ]; then
  install_dir="$install_dir/bonnx-$target"
fi

cp "$install_dir/bonnx" "$PREFIX/bin/bonnx"
chmod 755 "$PREFIX/bin/bonnx"

if [ -f "$install_dir/$lib" ]; then
  cp "$install_dir/$lib" "$PREFIX/lib/$lib"
  chmod 755 "$install_dir/$lib"
fi

if [ -f "$install_dir/bonnx.h" ]; then
  cp "$install_dir/bonnx.h" "$PREFIX/include/bonnx.h"
fi

echo "bonnx: installed to $PREFIX/bin/bonnx"
echo "bonnx: shared library at $PREFIX/lib/$lib (header at $PREFIX/include/bonnx.h)"
case ":${PATH}:" in
  *":$PREFIX/bin:"*) ;;
  *) echo "bonnx: add $PREFIX/bin to PATH to run 'bonnx' directly" ;;
esac
