#!/usr/bin/env bash
# Says what the tests with Metal showed, from what metal.yml knows of its jobs:
#
#   PLAN     whether they had to run, or nothing if that is not known
#   RESULT   what became of the job
#   STARTED  true if it got a Mac
#
# Fails unless they passed, were not needed or no Mac was there to run them.
set -euo pipefail

case "$PLAN/$RESULT/$STARTED" in
  false/skipped/) echo "This change cannot break the tests with Metal." ;;
  true/success/true) echo "The tests with Metal passed on GitHub's Mac." ;;
  true/failure/ | true/cancelled/ | true/abandoned/)
    say="GitHub had no Mac, so the tests with Metal did NOT run. Run scripts/metal-tests.sh on a Mac before the merge and write its last line in the pull request. That run counts."
    echo "::warning title=No Mac::$say"
    echo "**$say**" >>"${GITHUB_STEP_SUMMARY:-/dev/null}"
    ;;
  *)
    echo "::error::the tests with Metal did not pass: plan '$PLAN', result '$RESULT', started '$STARTED'"
    exit 1
    ;;
esac
