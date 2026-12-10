#!/usr/bin/env bash
# Builds the project and runs two experiments, saving logs and results:
#
#   1. Real images: the USC-SIPI Textures + Miscellaneous volumes
#      (~200 images, 256x256 to 1024x1024), downloaded on first use.
#   2. Many small images: 500 synthetic 256x256 images.
#
# Extra arguments are passed to both runs, e.g.  ./run.sh --streams 8
set -euo pipefail
cd "$(dirname "$0")"

make build

has_images() {
  ls "$1"/*.pgm "$1"/*.ppm >/dev/null 2>&1
}

run_experiment() {
  local name="$1"
  shift
  local log="logs/${name}.log"
  mkdir -p logs "output/${name}"
  echo
  echo "################ Experiment: ${name} ################"
  if ! ./bin/image_pipeline --output_dir "output/${name}" "$@" 2>&1 |
      tee "${log}"; then
    echo "WARNING: experiment '${name}' reported an error (see ${log})."
  fi
  python3 scripts/make_contact_sheet.py "output/${name}" 6 || true
  echo "Log saved to ${log}"
}

# --- Experiment 1: SIPI images ---------------------------------------------
if ! has_images data/input; then
  echo "No images in data/input: downloading the SIPI data set..."
  bash scripts/fetch_sipi_data.sh || echo "WARNING: SIPI download failed."
fi
if has_images data/input; then
  run_experiment sipi --input_dir data/input --sigma 2.0 --streams 4 \
    --max_saved 12 "$@"
else
  echo "Skipping the SIPI experiment (no data). See INSTALL."
fi

# --- Experiment 2: hundreds of small images ---------------------------------
GENERATE=()
if ! has_images data/synthetic; then
  GENERATE=(--generate 500 --generate_size 256)
fi
run_experiment synthetic --input_dir data/synthetic \
  ${GENERATE[@]+"${GENERATE[@]}"} \
  --sigma 1.5 --streams 4 --max_saved 12 "$@"

# --- Collect the run summaries into one Markdown file ------------------------
{
  echo "# Results of the latest run ($(date '+%Y-%m-%d %H:%M'))"
  echo
  echo "Generated automatically by run.sh from logs/*.log."
  for name in sipi synthetic; do
    [[ -f "logs/${name}.log" ]] || continue
    echo
    echo "## Experiment: ${name}"
    echo
    echo '```'
    grep -E '^(GPU:|Images:)' "logs/${name}.log" || true
    sed -n '/==== Summary ====/,$p' "logs/${name}.log"
    echo '```'
    echo
    echo "![${name} contact sheet](${name}/contact_sheet.png)"
  done
} > output/SUMMARY.md

echo
echo "Done. Summary: output/SUMMARY.md | logs: logs/ | per-image results:" \
     "output/*/results.csv"
