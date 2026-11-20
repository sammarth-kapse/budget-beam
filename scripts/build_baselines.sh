#!/usr/bin/env bash
# Builds the authors' code for the `baselines` step (tasks B1, B2), outside our core.
#
#   scripts/build_baselines.sh            # into $BUDGET_BEAM_EXTERNAL (default $BUDGET_BEAM_DATA/external)
#
# Clones DARTH (which ships LAET and the plain HNSW baseline) and LightGBM at the
# commits pinned in baselines/pins.env, refuses a checkout that is not exactly the
# pin, builds LightGBM, then the DARTH tree and our driver (baselines/CMakeLists.txt),
# and writes manifest.json with the URLs, commits, compiler and flags. Nothing is
# copied into git.
set -euo pipefail

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! -x "$REPO/.venv/bin/python" || ! -f "$REPO/.venv/pyvenv.cfg" ]]; then
    echo "Budget Beam requires .venv/bin/python. See README.md." >&2
    exit 1
fi
source "$REPO/baselines/pins.env"
DATA=${BUDGET_BEAM_DATA:-$REPO/data}
EXT=${BUDGET_BEAM_EXTERNAL:-$DATA/external}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
mkdir -p "$EXT"
EXT=$(cd -- "$EXT" && pwd)

checkout() {  # url commit folder [tag]
    local url=$1 commit=$2 dir=$3 tag=${4:-}
    if [[ ! -d "$dir/.git" ]]; then
        if [[ -n "$tag" ]]; then
            git clone --quiet --recursive --depth 1 --branch "$tag" "$url" "$dir"
        else
            git clone --quiet "$url" "$dir"
        fi
    fi
    if [[ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]]; then
        git -C "$dir" fetch --quiet origin "$commit"
        git -C "$dir" -c advice.detachedHead=false checkout --quiet "$commit"
        git -C "$dir" submodule update --quiet --init --recursive
    fi
    [[ "$(git -C "$dir" rev-parse HEAD)" == "$commit" ]] || { echo "$dir is not at $commit" >&2; exit 1; }
    if [[ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]]; then
        echo "$dir has local changes; the authors' code must be used as pinned" >&2; exit 1
    fi
}

checkout "$DARTH_URL" "$DARTH_COMMIT" "$EXT/darth"
checkout "$LIGHTGBM_URL" "$LIGHTGBM_COMMIT" "$EXT/lightgbm" "$LIGHTGBM_TAG"

OMP_FLAGS=()
CXX_FLAGS=""
LINK_FLAGS=""
if [[ "$(uname)" == Darwin ]]; then
    # Apple clang has no OpenMP of its own: Homebrew's libomp. The DARTH executables
    # include omp.h directly, which GCC on Linux finds without a path.
    OMP=$(brew --prefix libomp)
    OMP_FLAGS=(-DOpenMP_ROOT="$OMP")
    CXX_FLAGS="-I$OMP/include"
    LINK_FLAGS="-L$OMP/lib -lomp"
fi

cmake -S "$EXT/lightgbm" -B "$EXT/lightgbm-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$EXT/lightgbm-install" ${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"} > "$EXT/lightgbm-config.log"
cmake --build "$EXT/lightgbm-build" -j "$JOBS" > "$EXT/lightgbm-build.log"
cmake --install "$EXT/lightgbm-build" > /dev/null

# The DARTH README's flags (Release, no GPU, no Python), plus the OpenMP paths above.
CONFIG=(-DCMAKE_BUILD_TYPE=Release -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF
        -DBUILD_TESTING=OFF -DLIGHTGBM_ROOT="$EXT/lightgbm-install" -DDARTH_SOURCE="$EXT/darth"
        ${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"} -DCMAKE_CXX_FLAGS="$CXX_FLAGS" -DCMAKE_EXE_LINKER_FLAGS="$LINK_FLAGS")
cmake -S "$REPO/baselines" -B "$EXT/build" "${CONFIG[@]}" > "$EXT/darth-config.log"
printf '%s\n' "${CONFIG[@]}" > "$EXT/cmake_config.txt"
cmake --build "$EXT/build" -j "$JOBS" --target darth_pipeline laet_pipeline bb_official_driver \
    > "$EXT/darth-build.log"

CXX=$(grep -m1 '^CMAKE_CXX_COMPILER:' "$EXT/build/CMakeCache.txt" | cut -d= -f2)
DRIVER_SHA=$(cat "$REPO/baselines/driver/counting.h" "$REPO/baselines/driver/official_driver.cpp" \
             "$REPO/baselines/driver/summary.h" "$REPO/baselines/CMakeLists.txt" \
             | shasum -a 256 | cut -d' ' -f1)
"$REPO/.venv/bin/python" - "$EXT/manifest.json" <<EOF
import json, platform, subprocess, sys
compiler = subprocess.run(["$CXX", "--version"], capture_output=True, text=True).stdout
json.dump({
    "darth": {"url": "$DARTH_URL", "commit": "$DARTH_COMMIT"},
    "lightgbm": {"url": "$LIGHTGBM_URL", "tag": "$LIGHTGBM_TAG", "commit": "$LIGHTGBM_COMMIT"},
    "build_type": "Release",
    "cmake_config": open("$EXT/cmake_config.txt").read().splitlines(),
    "compiler": compiler.splitlines()[0] if compiler else "$CXX",
    "platform": platform.platform(), "driver_sha256": "$DRIVER_SHA",
    "bb_commit": subprocess.run(["git", "-C", "$REPO", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip(),
    "binaries": {"darth_pipeline": "$EXT/build/darth/darth-runners/darth_pipeline",
                 "laet_pipeline": "$EXT/build/darth/competitors/laet/laet_pipeline",
                 "driver": "$EXT/build/bb_official_driver"},
}, open(sys.argv[1], "w"), indent=2)
EOF
echo "built the authors' code in $EXT (manifest.json)"
