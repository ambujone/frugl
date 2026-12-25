#!/usr/bin/env bash
# Prints true if a pull request of this repository ran all tests on exactly the
# files that are checked out, and false if not. test.yml leaves an artifact
# with the name of the tree when all tests passed.
#
# Also false if that run kept what cc compiled, which it does when much was
# new. Then main has to run the tests, because the other pull requests get
# only main's cache.
#
# Needs GH_TOKEN with read access to the repository's Actions.
set -euo pipefail

actions="repos/$GITHUB_REPOSITORY/actions"
tree=$(git rev-parse 'HEAD^{tree}')
for run in $(gh api "$actions/artifacts?name=tested-$tree&per_page=100" --jq '.artifacts[]
    | select(.workflow_run.head_repository_id == .workflow_run.repository_id) | .workflow_run.id'); do
  passed=$(gh api "$actions/runs/$run" --jq '.conclusion == "success" and .event == "pull_request"
    and .path == ".github/workflows/test.yml"')
  kept=$(gh api --paginate "$actions/caches?key=cc2-&per_page=100" --jq ".actions_caches[]
    | select(.key | test(\"-$run-[0-9]+\$\")) | .id")
  if [ "$passed" = true ] && [ -z "$kept" ]; then
    echo true
    exit
  fi
done
echo false
