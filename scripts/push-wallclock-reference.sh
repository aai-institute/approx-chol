#!/usr/bin/env bash
# Push a changed wall-clock reference to a new branch for review (#60).
# It only links the pull request: bot-opened ones skip the required checks.
#
# Usage: push-wallclock-reference.sh <branch> <cpu> <best_ns> <source_sha>
set -euo pipefail

branch="$1"
cpu="$2"
best_ns="$3"
source_sha="$4"
ref_file="benches/wallclock_reference.json"
summary="${GITHUB_STEP_SUMMARY:-/dev/null}"

if git diff --quiet -- "$ref_file"; then
  printf 'Reference unchanged, so no branch was pushed.\n' | tee -a "$summary"
  exit 0
fi

if [ -n "$(git ls-remote --heads origin "refs/heads/$branch")" ]; then
  printf 'Branch `%s` already proposes a reference for `%s`, so nothing was pushed. Open or merge its pull request.\n' \
    "$branch" "$cpu" | tee -a "$summary"
  exit 0
fi

git config user.name "github-actions[bot]"
git config user.email "github-actions[bot]@users.noreply.github.com"
git switch -c "$branch"
git add "$ref_file"
git commit -m "chore(perf): wall-clock reference of ${best_ns}ns for ${cpu} (#60)" -m "Measured on ${source_sha}."
git push origin "$branch"

repo_url="${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY:-}"
printf 'Proposed a reference of %s ns for `%s`, measured on `%s`.\n\n[Open the pull request](%s/compare/main...%s?expand=1) — opening it yourself runs the required checks, which a bot-opened pull request cannot.\n' \
  "$best_ns" "$cpu" "$source_sha" "$repo_url" "$branch" | tee -a "$summary"
