#!/usr/bin/env bash
# Prints the run of a pull request of this repository that passed all tests on
# exactly the files that are checked out, and nothing if there is none.
# test.yml leaves an artifact with the name of the tree when all tests passed.
#
# Needs GH_TOKEN with read access to the repository's Actions.
set -euo pipefail

actions="repos/$GITHUB_REPOSITORY/actions"
tree=$(git rev-parse 'HEAD^{tree}')
for run in $(gh api "$actions/artifacts?name=tested-$tree&per_page=100" --jq '.artifacts[]
    | select(.workflow_run.head_repository_id == .workflow_run.repository_id) | .workflow_run.id'); do
  if [ "$(gh api "$actions/runs/$run" --jq '.conclusion == "success" and .event == "pull_request"
      and .path == ".github/workflows/test.yml"')" = true ]; then
    echo "$run"
    exit
  fi
done
