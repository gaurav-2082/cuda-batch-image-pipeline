#!/usr/bin/env bash
# Downloads the USC-SIPI "Textures" (155 grayscale images, 512x512 and
# 1024x1024) and "Miscellaneous" (44 gray/colour images, 256x256 to
# 1024x1024) volumes and converts the TIFF files to PGM/PPM in data/input.
#
# Source: https://sipi.usc.edu/database/database.php
set -euo pipefail

cd "$(dirname "$0")/.."
BASE_URL="${SIPI_BASE_URL:-https://sipi.usc.edu/database}"
RAW_DIR="data/raw"
OUT_DIR="data/input"
VOLUMES=(textures misc)

mkdir -p "${RAW_DIR}" "${OUT_DIR}"

download() {
  local url="$1" target="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "${target}" "${url}"
  else
    wget -O "${target}" "${url}"
  fi
}

for volume in "${VOLUMES[@]}"; do
  archive="${RAW_DIR}/${volume}.tar.gz"
  if [[ ! -s "${archive}" ]]; then
    echo "Downloading SIPI volume '${volume}'..."
    download "${BASE_URL}/${volume}.tar.gz" "${archive}"
  fi
  mkdir -p "${RAW_DIR}/${volume}"
  tar -xzf "${archive}" -C "${RAW_DIR}/${volume}"
done

python3 scripts/convert_to_pnm.py "${RAW_DIR}" "${OUT_DIR}"
echo "Images ready in ${OUT_DIR}: $(ls "${OUT_DIR}" | grep -cE '\.(pgm|ppm)$')"
