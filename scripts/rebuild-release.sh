#!/usr/bin/env bash
# Builds the Linux binary of a release again and compares it with the published
# one byte for byte:
#
#   scripts/rebuild-release.sh v0.5.13
#
# It builds the sources of that tag in this clone, for the processor of this
# computer. The build runs in Docker on the Ubuntu of release.yml, because the
# binary holds a few startup files of the system's C library and compiler. The
# published binary names the versions of Rust and of Ubuntu's GCC that built
# it. Ubuntu's servers have only the newest GCC, so that one package comes from
# Launchpad, which keeps them all. The path of this folder and the time do not
# change the binary.
set -euo pipefail

fail() {
  echo "$1" >&2
  exit 1
}

tag=${1:-}
[ -n "$tag" ] || fail "name the release to build, such as: $0 v0.5.13"
cd "$(dirname "$0")/.."
git rev-parse -q --verify "refs/tags/$tag" >/dev/null ||
  fail "this clone has no tag $tag. Get the tags with: git fetch --tags"
case $(uname -m) in
  x86_64) name=frugl-linux-x86_64 target=x86_64-unknown-linux-gnu ;;
  aarch64 | arm64) name=frugl-linux-arm64 target=aarch64-unknown-linux-gnu ;;
  *) fail "there is no Linux release for $(uname -m). Run this on x86_64 or arm64" ;;
esac

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
curl -fsSL "https://github.com/ambujone/frugl/releases/download/$tag/$name.tar.gz" |
  tar -xz -C "$dir"
published=$dir/$name/frugl
rust=$(grep -aoE 'rustc version [0-9]+\.[0-9]+\.[0-9]+' "$published" | head -1 || true)
rust=${rust##* }
gcc=$(grep -aoE 'GCC: \(Ubuntu [^)]+' "$published" | head -1 || true)
gcc=${gcc##* }
[ -n "$rust" ] && [ -n "$gcc" ] ||
  fail "the published binary does not name its versions of Rust and GCC"

echo "building $tag with Rust $rust and the files of GCC $gcc"
git archive "$tag" | docker run --rm -i ubuntu:22.04 bash -euo pipefail -c '
  exec 3>&1 >&2
  mkdir /frugl && cd /frugl && tar -x
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -yqq --no-install-recommends ca-certificates curl gcc libc6-dev
  deb=libgcc-11-dev_$3_$(dpkg --print-architecture).deb
  curl -fsSLO "https://launchpad.net/ubuntu/+archive/primary/+files/$deb"
  dpkg-deb -x "$deb" /
  curl -fsSL https://sh.rustup.rs |
    sh -s -- -yq --profile minimal --default-toolchain "$1"
  . ~/.cargo/env
  cargo build --release --locked -p frugl-cli --target "$2"
  cat "target/$2/release/frugl" >&3
' - "$rust" "$target" "$gcc" 2>"$dir/log" >"$dir/frugl" ||
  fail "the build failed: $(tail -20 "$dir/log")"

(cd "$dir" && sha256sum "$name/frugl" frugl) | sed "s#$name/frugl#published#; s#frugl\$#built here#"
cmp "$dir/frugl" "$published" || fail "the two binaries differ. Ubuntu may have changed its C library since the release.
Please report it with the lines above: https://github.com/ambujone/frugl/issues"
echo "the two binaries are the same"
