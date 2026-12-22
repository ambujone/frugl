#!/usr/bin/env bash
# Prints true if the full macOS suite passed on the commit that is checked out
# and false if not. The runs of pull requests do not count: their macOS job has
# the same name but runs only the tests with Metal.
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
    | select(.name | test("(^| / )test \\(macos-latest, 1, 1\\)$"))
    | select(.conclusion == "success") | .id')
  if [ -n "$passed" ]; then
    echo true
    exit
  fi
done
echo false
