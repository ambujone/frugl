#!/usr/bin/env bash
# Installs OpenBLAS on GitHub's Ubuntu runners.
set -euo pipefail

# Some runners have an empty list of Ubuntu's package servers, so apt finds
# no Ubuntu package: https://github.com/actions/runner-images/issues/15501
list=/etc/apt/sources.list.d/ubuntu.sources
if ! grep -qs '^URIs:' "$list"; then
  echo "$list is empty, writing it"
  . /etc/os-release
  sudo tee "$list" <<EOF
Types: deb
URIs: http://archive.ubuntu.com/ubuntu
Suites: $VERSION_CODENAME $VERSION_CODENAME-updates $VERSION_CODENAME-security
Components: main universe
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF
fi

sudo apt-get update
sudo apt-get install -y libopenblas-dev
