#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VERSION="$(sed -n '/^\[workspace\.package\]/,/^\[/{s/^version *= *"\([^"]*\)"/\1/p;}' Cargo.toml | head -n1)"
if [[ -z "$VERSION" ]]; then
    echo "error: could not parse [workspace.package].version from Cargo.toml" >&2
    exit 1
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT_DIR/target}"
BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"

echo "Building NextVC v${VERSION} release binary..."
CARGO_TARGET_DIR="$TARGET_DIR" CARGO_BUILD_JOBS="$BUILD_JOBS" \
    cargo build --release --bin nextvc --manifest-path "$ROOT_DIR/Cargo.toml"

BIN_PATH="$TARGET_DIR/release/nextvc"
if [[ ! -x "$BIN_PATH" ]]; then
    echo "error: release binary not found at $BIN_PATH" >&2
    exit 1
fi

echo "Verifying release binary (--version and --self-test)..."
"$BIN_PATH" --version
"$BIN_PATH" --self-test

PKG_NAME="nextvc-v${VERSION}-linux-x86_64"
DIST_DIR="$ROOT_DIR/dist"
STAGE_DIR="$DIST_DIR/$PKG_NAME"
ZIP_PATH="$DIST_DIR/${PKG_NAME}.zip"

rm -rf "$STAGE_DIR" "$ZIP_PATH"
mkdir -p "$STAGE_DIR"

cp "$BIN_PATH" "$STAGE_DIR/nextvc"
chmod 0755 "$STAGE_DIR/nextvc"
cp "$ROOT_DIR/README.md" "$STAGE_DIR/README.md"
cp "$ROOT_DIR/LICENSE" "$STAGE_DIR/LICENSE"
cp "$ROOT_DIR/MODELS_LICENSE.md" "$STAGE_DIR/MODELS_LICENSE.md"
cp "$ROOT_DIR/THIRD_PARTY_NOTICES.md" "$STAGE_DIR/THIRD_PARTY_NOTICES.md"

(
    cd "$STAGE_DIR"
    sha256sum nextvc README.md LICENSE MODELS_LICENSE.md THIRD_PARTY_NOTICES.md > SHA256SUMS.txt
)

(
    cd "$DIST_DIR"
    zip -r -9 "${PKG_NAME}.zip" "$PKG_NAME"
    sha256sum "${PKG_NAME}.zip" > SHA256SUMS.txt
)

rm -rf "$STAGE_DIR"

echo "Created release archive: $ZIP_PATH"
ls -lh "$ZIP_PATH" "$DIST_DIR/SHA256SUMS.txt"
