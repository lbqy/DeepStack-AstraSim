#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
ASTRA_SOURCE="$ROOT/.cache/astra-source"
ASTRA_UPSTREAM=${ASTRA_UPSTREAM:-https://github.com/astra-sim/astra-sim.git}
ASTRA_COMMIT=4ce9ecfe746a3ee5fe47559a11d91644d641fa7f
if [[ ! -d "$ASTRA_SOURCE/.git" ]]; then
    mkdir -p "$(dirname "$ASTRA_SOURCE")"
    git clone --no-hardlinks "$ASTRA_UPSTREAM" "$ASTRA_SOURCE"
    git -C "$ASTRA_SOURCE" checkout "$ASTRA_COMMIT"
fi
test "$(git -C "$ASTRA_SOURCE" rev-parse HEAD)" = "$ASTRA_COMMIT"
git -C "$ASTRA_SOURCE" submodule update --init --recursive \
    extern/graph_frontend/chakra extern/helper/fmt extern/helper/spdlog \
    extern/network_backend/analytical extern/remote_memory_backend/analytical
PROTO_DIR="$ASTRA_SOURCE/extern/graph_frontend/chakra/schema/protobuf"
if [[ ! -f "$PROTO_DIR/et_def.pb.cc" || ! -f "$PROTO_DIR/et_def.pb.h" ]]; then
    protoc --proto_path="$PROTO_DIR" --cpp_out="$PROTO_DIR" "$PROTO_DIR/et_def.proto"
fi
if [[ ! -f "$PROTO_DIR/et_def.desc" ]]; then
    protoc --proto_path="$PROTO_DIR" --descriptor_set_out="$PROTO_DIR/et_def.desc" "$PROTO_DIR/et_def.proto"
fi
python3 "$SCRIPT_DIR/patch_upstream.py" "$ASTRA_SOURCE"
cmake -S "$SCRIPT_DIR" -B "$SCRIPT_DIR/build" -DASTRA_SOURCE="$ASTRA_SOURCE" -DCMAKE_BUILD_TYPE=Release
cmake --build "$SCRIPT_DIR/build" --parallel "${BUILD_JOBS:-4}"
ctest --test-dir "$SCRIPT_DIR/build" --output-on-failure
