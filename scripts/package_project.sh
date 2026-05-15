#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
PACKAGE_DIR_NAME="wyy"
STAGE_DIR="$DIST_DIR/$PACKAGE_DIR_NAME"
TIMESTAMP="$(date +"%Y%m%d-%H%M%S")"
ARCHIVE_PATH="$DIST_DIR/${PACKAGE_DIR_NAME}-${TIMESTAMP}.zip"

rm -rf "$STAGE_DIR"
mkdir -p "$DIST_DIR"

rsync -a \
  --exclude ".git" \
  --exclude ".venv" \
  --exclude ".pytest_cache" \
  --exclude "__pycache__" \
  --exclude "*.pyc" \
  --exclude "uploads" \
  --exclude "dist" \
  --exclude "datasets_for_silk" \
  --exclude "datasets_for_silk.zip" \
  --exclude "models/sam_vit_b.pth" \
  --exclude ".DS_Store" \
  "$ROOT_DIR/" "$STAGE_DIR/"

(
  cd "$DIST_DIR"
  rm -f "$(basename "$ARCHIVE_PATH")"
  zip -qr "$(basename "$ARCHIVE_PATH")" "$PACKAGE_DIR_NAME"
)

echo "Package created: $ARCHIVE_PATH"
