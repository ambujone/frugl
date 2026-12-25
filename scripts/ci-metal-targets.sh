#!/usr/bin/env bash
# Prints the arguments that make cargo build only tests whose files say
# "metal". No other test can have it in its name.
set -euo pipefail
cd "$(dirname "$0")/.."

echo --lib --bins
git grep -li metal -- 'crates/*/src/*.rs' 'crates/*/tests/*.rs' | while IFS=/ read -r _ crate kind file rest; do
  echo -p "$crate"
  [ "$kind" = tests ] || continue
  if [ -z "$rest" ]; then
    echo --test "${file%.rs}"
  elif [ -f "crates/$crate/tests/$file/main.rs" ]; then
    echo --test "$file"
  else
    # A module that every test of the crate can use.
    for t in "crates/$crate"/tests/*.rs "crates/$crate"/tests/*/main.rs; do
      [ ! -f "$t" ] || { t=${t%/main.rs}; echo --test "$(basename "$t" .rs)"; }
    done
  fi
done | sort -u
