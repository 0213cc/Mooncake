#!/usr/bin/env bash
# Build both drivers against a Release TENT build made with Unix Makefiles.
set -euo pipefail

if (( $# != 2 )); then
    echo "usage: $0 CMAKE_BUILD_DIR OUTPUT_DIR" >&2
    exit 2
fi
build=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
flags="$build/mooncake-transfer-engine/tent/tests/CMakeFiles/tent_transport_selector_test.dir/flags.make"
if [[ ! -s "$flags" ]]; then
    echo "Generate a Unix Makefiles build with USE_TENT, USE_CUDA and BUILD_UNIT_TESTS on." >&2
    exit 2
fi

# Consume the generated definitions to match the ABI used by libtent_shared.
read -ra defs <<<"$(grep '^CXX_DEFINES =' "$flags" | cut -d= -f2-)"
read -ra includes <<<"$(grep '^CXX_INCLUDES =' "$flags" | cut -d= -f2-)"
read -ra extra <<<"${CPPFLAGS:-}"
read -ra libs <<<"${LDFLAGS:-}"
cuda=${CUDA_HOME:-/usr/local/cuda}
for lib in mooncake-common/libasio.so \
           mooncake-transfer-engine/tent/src/libtent_shared.so \
           mooncake-transfer-engine/tent/plugins/cuda/libtent_cuda.so \
           mooncake-transfer-engine/tent/src/metrics/libtent_metrics.so; do
    if [[ -f "$build/$lib" ]]; then
        cp -L "$build/$lib" "$out/"
        strip --strip-debug "$out/${lib##*/}"
    fi
done
test -s "$out/libtent_shared.so"
for driver in bench paths; do
    "${CXX:-c++}" "${defs[@]}" "${includes[@]}" "${extra[@]}" -std=c++20 \
        -O3 -pthread -Wall -Wextra -Wno-unused-parameter \
        "$here/bandwidth_$driver.cpp" -L"$out" -L"$cuda/lib64" \
        "${libs[@]}" -ltent_shared -lcudart -Wl,-rpath,'$ORIGIN' -o "$out/$driver"
done
(cd "$out" && sha256sum bench paths ./*.so)
