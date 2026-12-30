#!/bin/sh
# Build and package portable bonnx release artifacts.
#
# Uses Blood's portable target baselines (never BLOOD_CPU=native) with
# --opt 3 --lto thin so shipped binaries run across machines of each arch.
# Ships: bonnx (CLI), libbonnx.{so,dylib}, bonnx.h, and bonnx.wasm.
#
# Usage:
#   sh scripts/package.sh                          # build native archive + wasm into dist/
#   sh scripts/package.sh --native                 # build native archive only
#   sh scripts/package.sh --native --stage-npm     # stage into packages/executables/<target>/
#   sh scripts/package.sh --python-wheel           # build platform wheel with bundled libbonnx
#   sh scripts/package.sh --wasm                   # build bonnx.wasm into dist/
#   sh scripts/package.sh --skip-build             # re-package existing root build outputs
set -eu

MODE="all"
SKIP_BUILD=0
STAGE_NPM=0
BUILD_WHEEL=0
for arg in "$@"; do
  case "$arg" in
    --native) MODE="native" ;;
    --wasm) MODE="wasm" ;;
    --all) MODE="all" ;;
    --stage-npm) STAGE_NPM=1 ;;
    --python-wheel) MODE="native"; BUILD_WHEEL=1 ;;
    --skip-build) SKIP_BUILD=1 ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "usage: $0 [--all|--native|--wasm] [--stage-npm] [--python-wheel] [--skip-build]" >&2
      exit 1
      ;;
  esac
done

platform="$(uname -sm)"
case "$platform" in
  "Linux x86_64")
    target="linux-x86_64"
    npm_suffix="linux-x64"
    lib="libbonnx.so"
    wheel_plat="manylinux_2_28_x86_64"
    ;;
  "Linux aarch64")
    target="linux-arm64"
    npm_suffix="linux-arm64"
    lib="libbonnx.so"
    wheel_plat="manylinux_2_28_aarch64"
    ;;
  "Darwin arm64")
    target="macos-arm64"
    npm_suffix="darwin-arm64"
    lib="libbonnx.dylib"
    wheel_plat="macosx_15_0_arm64"
    ;;
  *)
    echo "unsupported host platform: $platform" >&2
    exit 1
    ;;
esac

repo_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$repo_root"

unset BLOOD_CPU || true
mkdir -p dist

if [ "$MODE" = "all" ] || [ "$MODE" = "native" ]; then
  if [ "$SKIP_BUILD" -eq 0 ]; then
    echo "==> Building portable native artifacts for $target"
    blood build bonnx_cli.main --opt 3 --lto thin -o bonnx
    blood build bonnx_embed_cli.main --opt 3 --lto thin -o bonnx-embed
    blood build bonnx_lib.bonnx_version --emit cdylib --emit-header bonnx.h --opt 3 --lto thin -o "$lib"
  fi
  if [ "$STAGE_NPM" -eq 1 ]; then
    npm_dir="packages/executables/$npm_suffix"
    rm -rf "$npm_dir/bin" "$npm_dir/lib" "$npm_dir/include"
    mkdir -p "$npm_dir/bin" "$npm_dir/lib" "$npm_dir/include"
    cp bonnx "$npm_dir/bin/bonnx"
    chmod 755 "$npm_dir/bin/bonnx"
    cp "$lib" "$npm_dir/lib/$lib"
    cp bonnx.h "$npm_dir/include/bonnx.h"
    echo "ok: staged $npm_dir/{bin,lib,include}"
  fi
  if [ "$BUILD_WHEEL" -eq 1 ]; then
    py_lib_dir="sdk/python/src/bonnx/_lib"
    rm -rf "$py_lib_dir" sdk/python/dist sdk/python/build sdk/python/src/*.egg-info
    mkdir -p "$py_lib_dir"
    cp "$lib" "$py_lib_dir/$lib"
    (
      cd sdk/python
      BONNX_WHEEL_PLAT="$wheel_plat" python3 -m build --wheel --outdir "$repo_root/dist/python"
    )
    rm -rf "$py_lib_dir" sdk/python/build sdk/python/src/*.egg-info
    echo "ok: built platform wheel ($wheel_plat) in dist/python/"
  fi
  if [ "$STAGE_NPM" -eq 0 ] && [ "$BUILD_WHEEL" -eq 0 ]; then
    stage="dist/bonnx-$target"
    rm -rf "$stage" "dist/bonnx-$target.tar.gz"
    mkdir -p "$stage"
    cp bonnx "$stage/bonnx"
    cp bonnx-embed "$stage/bonnx-embed"
    cp "$lib" "$stage/$lib"
    cp bonnx.h "$stage/bonnx.h"
    cp LICENSE README.md "$stage/"
    tar -C dist -czf "dist/bonnx-$target.tar.gz" "bonnx-$target"
    rm -rf "$stage"
    echo "ok: dist/bonnx-$target.tar.gz"
  fi
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "wasm" ]; then
  if [ "$SKIP_BUILD" -eq 0 ]; then
    echo "==> Building portable bonnx.wasm and bonnx_embed.wasm"
    blood build bonnx_lib.bonnx_version --emit cdylib --target wasm32-unknown-unknown --opt 3 --lto thin -o bonnx.wasm
    blood build bonnx_embed.bonnx_version --emit cdylib --target wasm32-unknown-unknown --opt 3 --lto thin -o bonnx_embed.wasm
  fi
  cp bonnx.wasm dist/bonnx.wasm
  if [ -f bonnx_embed.wasm ]; then
    cp bonnx_embed.wasm dist/bonnx_embed.wasm
  fi
  echo "ok: dist/*.wasm"
fi

if [ "$STAGE_NPM" -eq 0 ] && [ "$BUILD_WHEEL" -eq 0 ]; then
  (
    cd dist
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum bonnx-*.tar.gz *.wasm 2>/dev/null > SHA256SUMS.txt || true
    else
      shasum -a 256 bonnx-*.tar.gz *.wasm 2>/dev/null > SHA256SUMS.txt || true
    fi
  )
  echo "ok: dist/SHA256SUMS.txt"
fi
