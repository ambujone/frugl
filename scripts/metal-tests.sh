#!/usr/bin/env bash
# Runs the tests with Metal on a Mac, as metal.yml does for a pull request. Takes
# more arguments for nextest.
set -euo pipefail
cd "$(dirname "$0")/.."

# Tests that cannot match are not built, see ci-metal-targets.sh.
read -ra targets <<<"$(scripts/ci-metal-targets.sh | tr '\n' ' ')"
FRUGL_REQUIRE_TOOLS=1 cargo nextest run "${targets[@]}" --no-fail-fast "$@" \
  -E 'test(metal) + package(frugl-codegen-metal)'
echo "The tests with Metal passed on $(sysctl -n machdep.cpu.brand_string) at $(git describe --always --dirty --abbrev=12)"
