#!/usr/bin/env bash
# Puts ccache in front of the C compiler of the tests on GitHub's runners.
# The tests then still run `cc`, but C that was compiled before comes from
# $CCACHE_DIR.
set -euo pipefail

case "$RUNNER_OS" in
  Linux)
    sudo apt-get install -y ccache
    bin=/usr/lib/ccache
    ;;
  macOS)
    HOMEBREW_NO_AUTO_UPDATE=1 brew install -q ccache
    bin=$(brew --prefix ccache)/libexec
    ;;
  Windows)
    name=ccache-4.14.4-windows-x86_64
    bin=$RUNNER_TEMP/ccache
    mkdir -p "$bin"
    cd "$bin"
    curl -fsSLO --retry 3 "https://github.com/ccache/ccache/releases/download/v4.14.4/$name.zip"
    echo "e3084bd3660319dd27d561edb95e33a926b11ca1617985ea50ed8a2ec24fe80e  $name.zip" | sha256sum -c
    7z e -bso0 "$name.zip"
    cp ccache.exe x86_64-w64-mingw32-clang.exe
    bin=$(cygpath -w "$bin")
    ;;
esac
echo "$bin" >> "$GITHUB_PATH"

# The tests compile with -march=native, so an object file is only good for
# processors with the same features.
if [ "$RUNNER_OS" != macOS ]; then
  grep -m1 -E '^flags' /proc/cpuinfo > "$RUNNER_TEMP/cpu"
  echo "CCACHE_EXTRAFILES=$RUNNER_TEMP/cpu" >> "$GITHUB_ENV"
fi
