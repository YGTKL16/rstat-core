#!/usr/bin/env bash
# Runs scripts/generate_oracles.R using native Rscript if installed, or
# rootless podman/docker (eddelbuettel/r2u:24.04) with zero sudo required.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_REL="${1:-tests/golden/expected}"

if command -v Rscript >/dev/null 2>&1; then
  cd "${REPO_ROOT}"
  Rscript scripts/generate_oracles.R "${OUT_REL}"
  exit 0
fi

RUNTIME=""
if command -v podman >/dev/null 2>&1; then
  RUNTIME="podman"
elif command -v docker >/dev/null 2>&1; then
  RUNTIME="docker"
else
  echo "ERROR: neither Rscript nor podman/docker is installed." >&2
  exit 1
fi

echo "Running R oracle generator inside rootless ${RUNTIME} (eddelbuettel/r2u:24.04)..."
"${RUNTIME}" run --rm \
  -v "${REPO_ROOT}:/work:Z" \
  -w /work \
  docker.io/eddelbuettel/r2u:24.04 \
  bash -lc "
    DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null &&
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      r-base-core r-cran-sixsigma r-cran-qcc r-cran-mass r-cran-weibullr \
      r-cran-fitdistrplus r-cran-irr r-cran-suppdists r-cran-jsonlite >/dev/null &&
    Rscript scripts/generate_oracles.R '${OUT_REL}'
  "
