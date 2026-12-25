#!/usr/bin/env bash
# Puts ccache in front of the C compiler of the tests on GitHub's runners.
# The tests then still run `cc`, but C that was compiled before comes from
# $CCACHE_DIR.
set -euo pipefail

version=4.14.4
release=https://github.com/ccache/ccache/releases/download/v$version

case "$RUNNER_OS" in
  Linux)
    # Ubuntu's ccache is too old to ask the compiler what -march=native means.
    cpu=$(uname -m)
    case "$cpu" in
      x86_64) sum=dbc51b98cf6813a9c46b410d1859a010043a20e161f762e483079f87af6f34ba ;;
      aarch64) sum=c39dee23d2c9f65d1cfff62d44d93511d7f618978b4b436da806b137fe9799b4 ;;
    esac
    name=ccache-$version-linux-$cpu-glibc
    bin=$RUNNER_TEMP/ccache
    mkdir -p "$bin"
    cd "$bin"
    curl -fsSLO --retry 3 "$release/$name.tar.xz"
    echo "$sum  $name.tar.xz" | sha256sum -c
    tar -xJf "$name.tar.xz" --strip-components=1 "$name/ccache"
    ln -sf ccache cc
    ;;
  macOS)
    HOMEBREW_NO_AUTO_UPDATE=1 brew install -q ccache
    bin=$(brew --prefix ccache)/libexec
    ;;
  Windows)
    name=ccache-$version-windows-x86_64
    bin=$RUNNER_TEMP/ccache
    mkdir -p "$bin"
    cd "$bin"
    curl -fsSLO --retry 3 "$release/$name.zip"
    echo "e3084bd3660319dd27d561edb95e33a926b11ca1617985ea50ed8a2ec24fe80e  $name.zip" | sha256sum -c
    7z e -bso0 "$name.zip"
    # ccache knows a compiler by the time of its file, which is new whenever a
    # push to main installs the same compiler again. The version names the
    # commit of clang and the folder of the release.
    id=$(x86_64-w64-mingw32-clang --version | sha256sum | cut -d' ' -f1)
    echo "CCACHE_COMPILERCHECK=string:$id" >> "$GITHUB_ENV"
    cp ccache.exe x86_64-w64-mingw32-clang.exe
    bin=$(cygpath -w "$bin")
    ;;
esac
echo "$bin" >> "$GITHUB_PATH"

# The tests compile some C with -march=native, whose objects are only good for
# processors with the same features. ccache 4.12 and newer adds what the
# compiler makes of that flag to the key, so nothing about the processor is
# needed here. The other objects are good for every processor.
