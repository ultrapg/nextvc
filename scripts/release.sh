#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_BUILD=false
PUBLISH=false
OUT_DIR="$ROOT_DIR/dist"

usage() {
    cat <<'EOF'
Usage: scripts/release.sh [OPTIONS]

Build and package NextVC into a portable Linux .tar.gz release archive,
optionally creating or updating the matching GitHub release.

Options:
  --skip-build       Skip `cargo build --release` and package existing binary
  --publish          Create or update GitHub release v<version> via `gh`
  --out-dir <DIR>    Output directory for the .tar.gz archive (default: ./dist)
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build)
            SKIP_BUILD=true
            shift
            ;;
        --publish)
            PUBLISH=true
            shift
            ;;
        --out-dir)
            if [[ $# -lt 2 ]]; then
                echo "Error: --out-dir requires a path argument" >&2
                exit 1
            fi
            OUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

VERSION="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$ROOT_DIR/Cargo.toml" | head -n 1)"
if [[ -z "$VERSION" ]]; then
    echo "Error: Could not read package version from Cargo.toml" >&2
    exit 1
fi

TAG="v${VERSION}"
ARCH="$(uname -m)"
ARCHIVE_NAME="nextvc-linux-${ARCH}.tar.gz"

if [[ "$SKIP_BUILD" == false ]]; then
    echo "==> Building release binary ($TAG)..."
    cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml"
fi

BIN_PATH="$ROOT_DIR/target/release/nextvc"
if [[ ! -x "$BIN_PATH" ]]; then
    echo "Error: Release binary not found at $BIN_PATH" >&2
    exit 1
fi

STAGE_ROOT="$(mktemp -d)"
trap 'rm -rf "$STAGE_ROOT"' EXIT
STAGE="$STAGE_ROOT/nextvc"

mkdir -p "$STAGE/models/presets" "$OUT_DIR"
cp "$BIN_PATH" "$STAGE/nextvc"
chmod +x "$STAGE/nextvc"
cp "$ROOT_DIR"/models/presets/*.emb "$STAGE/models/presets/"
cp "$ROOT_DIR/README.md" "$STAGE/README.md"
cp "$ROOT_DIR/LICENSE" "$STAGE/LICENSE"

"$STAGE/nextvc" --version

ARCHIVE_PATH="$OUT_DIR/$ARCHIVE_NAME"
tar -czf "$ARCHIVE_PATH" -C "$STAGE_ROOT" nextvc
SHA256="$(sha256sum "$ARCHIVE_PATH" | awk '{print $1}')"
SIZE_HUMAN="$(ls -lh "$ARCHIVE_PATH" | awk '{print $5}')"

echo "==> Packaged $ARCHIVE_PATH ($SIZE_HUMAN)"
echo "==> SHA256: $SHA256"

if [[ "$PUBLISH" == true ]]; then
    if ! command -v gh >/dev/null 2>&1; then
        echo "Error: GitHub CLI (gh) is required for --publish" >&2
        exit 1
    fi

    NOTES_FILE="$STAGE_ROOT/release-notes.md"
    cat > "$NOTES_FILE" <<EOF
## Highlights

- **Neural AI Engine**: OpenVoice V2 \`ToneColorConverter\` ONNX streaming inference with 3.6 kHz consonant restoration and \`~0.68x\` RTF on CPU.
- **Self-Contained Runtime**: ONNX Runtime is statically linked into \`nextvc\`—no external \`libonnxruntime.so\` package required.
- **In-App Model Download**: If ONNX weights are not downloaded yet, the UI displays a simple one-click **Download** banner.
- **Hybrid AI & Pure DSP**: SwiftF0 neural pitch tracking paired with 48 kHz TD-PSOLA formant/pitch shifting, plus ultra-low-latency Pure DSP fallback.
- **Contextual Femaleness / Maleness Slider**: Continuous \`0%–150%\` gender intensity control synchronized across Neural, Hybrid, and DSP modes.
- **Virtual Microphone & Studio UI**: Automatic PipeWire/PulseAudio virtual microphone (\`NextVCMic\`) for Discord/OBS and interactive 4-tab \`egui\` interface.

## Included in \`${ARCHIVE_NAME}\`

- \`nextvc\` (Linux \`${ARCH}\` release binary with statically linked ONNX Runtime)
- \`models/presets/*.emb\` (\`androgynous\`, \`clear_female\`, \`deep_male\`, \`soft_female\`, \`warm_male\`)
- \`README.md\` & \`LICENSE\` (GPL-3.0)

## Quick Start

\`\`\`bash
tar -xzf ${ARCHIVE_NAME}
cd nextvc
./nextvc
\`\`\`

Click **Download** inside the app when prompted (or run \`./nextvc --download-models\`). See [README.md](README.md#troubleshooting) if you run into audio or library issues.

## Checksum

- \`${ARCHIVE_NAME}\` SHA256: \`${SHA256}\`
EOF

    REPO_SLUG="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
    echo "==> Publishing GitHub release $TAG on $REPO_SLUG..."
    if gh release view "$TAG" --repo "$REPO_SLUG" >/dev/null 2>&1; then
        gh release upload "$TAG" "$ARCHIVE_PATH" --repo "$REPO_SLUG" --clobber
        gh release edit "$TAG" --repo "$REPO_SLUG" --notes-file "$NOTES_FILE"
    else
        gh release create "$TAG" "$ARCHIVE_PATH" \
            --repo "$REPO_SLUG" \
            --target main \
            --title "$TAG — Self-Contained ONNX Runtime & In-App Model Downloader" \
            --notes-file "$NOTES_FILE"
    fi
fi
