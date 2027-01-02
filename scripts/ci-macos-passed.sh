#!/usr/bin/env bash
# Prints true if the full macOS suite passed on the commit that is checked out
# and false if not. All three parts have to pass in one run. The runs of pull
# requests do not count: they test a merge with main and not the commit itself.
#
# Needs GH_TOKEN with read access to the repository's Actions.
set -euo pipefail

runs="repos/$GITHUB_REPOSITORY/actions/runs"
sha=$(git rev-parse HEAD)
ids=$(gh api --paginate "$runs?head_sha=$sha&per_page=100" \
  --jq '.workflow_runs[] | select(.event != "pull_request") | .id')
for id in $ids; do
  # In a run of release.yml the name starts with that of the calling job.
  passed=$(gh api --paginate "$runs/$id/jobs?per_page=100" --jq '.jobs[]
    | select(.conclusion == "success") | .name
    | capture("(^| / )test \\(macos-latest, (?<part>[123]), 3\\)$").part' | sort -u | tr -d '\n')
  if [ "$passed" = 123 ]; then
    echo true
    exit
  fi
done
echo false
