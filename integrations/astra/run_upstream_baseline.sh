#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
ASTRA_SOURCE="$ROOT/.cache/astra-source"
OUTPUT=${1:-"$ROOT/results/astra_upstream_baseline"}
mkdir -p "$OUTPUT"
"$SCRIPT_DIR/build/bin/astra_upstream_analytical" \
    --workload-configuration="$ASTRA_SOURCE/examples/workload/microbenchmarks/all_gather/16npus_1MB/all_gather" \
    --system-configuration="$ASTRA_SOURCE/examples/system/native_collectives/Ring_4chunks.json" \
    --remote-memory-configuration="$ASTRA_SOURCE/examples/remote_memory/analytical/no_memory_expansion.json" \
    --network-configuration="$ASTRA_SOURCE/examples/network/analytical/Ring_16npus.yml" \
    --logging-folder="$OUTPUT/log" | tee "$OUTPUT/stdout.txt"
for rank in $(seq 0 15); do
    grep -q "sys\[$rank\] finished" "$OUTPUT/stdout.txt"
done
echo "Pinned upstream 16-rank AllGather baseline completed."
