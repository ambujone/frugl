#!/usr/bin/env bash
# nextest runs this before the tests, see .config/nextest.toml. If ccache is
# installed, the C that the tests compile is kept, as on CI, and the next run
# takes it from there. Without a working ccache the tests run as they are.
set -uo pipefail

cc=$(command -v cc) || exit 0
# On CI `cc` is ccache already.
[[ $(readlink -f "$cc") == *ccache* ]] && exit 0

# The folder and the size that the user set or the defaults of ccache. Tests
# move the home folder, which would give each a cache of its own.
kept=$(ccache --get-config cache_dir 2>/dev/null) || exit 0
size=$(ccache --get-config max_size 2>/dev/null) || exit 0
mkdir -p "$kept" 2>/dev/null && [ -w "$kept" ] || exit 0

# Where the packages of Linux and Homebrew put a `cc` that is ccache.
for dir in /usr/lib/ccache /usr/lib/ccache/bin /usr/lib64/ccache {/opt/homebrew,/usr/local}/opt/ccache/libexec; do
  [ -x "$dir/cc" ] || continue
  # ccache before 4.12 does not ask the compiler what -march=native means.
  cpu=$("$cc" -march=native -E -v -x c /dev/null 2>&1 | cksum)
  {
    echo "PATH=$dir:$PATH"
    echo "CCACHE_DIR=$kept"
    echo "CCACHE_MAXSIZE=$size"
    echo "CCACHE_NAMESPACE=${cpu%% *}"
  } >>"$NEXTEST_ENV"
  break
done
exit 0
