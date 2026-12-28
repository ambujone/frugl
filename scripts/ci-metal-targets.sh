#!/usr/bin/env bash
# Prints the arguments that make cargo build only tests whose files say
# "metal". No other test can have it in its name.
set -euo pipefail
cd "$(dirname "$0")/.."

# The program that has the tests of a file: most files of frugl-train are in all.rs.
program() {
  if [ -f "crates/$1/tests/all.rs" ] && ! grep -qx "name = \"$2\"" "crates/$1/Cargo.toml"; then
    echo --test all
  else
    echo --test "$2"
  fi
}

echo --lib --bins
git grep -li metal -- 'crates/*/src/*.rs' 'crates/*/tests/*.rs' | while IFS=/ read -r _ crate kind file rest; do
  echo -p "$crate"
  [ "$kind" = tests ] || continue
  if [ -z "$rest" ]; then
    program "$crate" "${file%.rs}"
  elif [ -f "crates/$crate/tests/$file/main.rs" ]; then
    echo --test "$file"
  else
    # A module that every test of the crate can use.
    for t in "crates/$crate"/tests/*.rs "crates/$crate"/tests/*/main.rs; do
      [ ! -f "$t" ] || { t=${t%/main.rs}; program "$crate" "$(basename "$t" .rs)"; }
    done
  fi
done | sort -u
