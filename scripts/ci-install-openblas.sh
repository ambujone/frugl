#!/usr/bin/env bash
# Installs OpenBLAS on GitHub's Ubuntu runners. With a folder as argument it
# keeps the packages there and takes them from there the next time, because
# Ubuntu's servers sometimes need seven minutes for these 10 MB.
set -euo pipefail

. /etc/os-release
debs=${1:-$(mktemp -d)}/$VERSION_CODENAME-$(dpkg --print-architecture)
if compgen -G "$debs/*.deb" >/dev/null && sudo dpkg -i "$debs"/*.deb; then
  exit
fi

# Some runners have an empty list of Ubuntu's package servers, so apt finds
# no Ubuntu package: https://github.com/actions/runner-images/issues/15501
list=/etc/apt/sources.list.d/ubuntu.sources
if ! grep -qs '^URIs:' "$list"; then
  echo "$list is empty, writing it"
  sudo tee "$list" <<EOF
Types: deb
URIs: http://archive.ubuntu.com/ubuntu
Suites: $VERSION_CODENAME $VERSION_CODENAME-updates $VERSION_CODENAME-security
Components: main universe
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF
fi

sudo apt-get update
mkdir -p "$debs/partial"
sudo apt-get install -y --download-only -o Dir::Cache::archives="$debs" libopenblas-dev
sudo apt-get install -y -o Dir::Cache::archives="$debs" libopenblas-dev
sudo rm -rf "$debs/partial" "$debs/lock"
sudo chown -R "$USER" "$debs"
