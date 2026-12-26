#!/usr/bin/env bash
# All tests, in a few parts side by side. Every failure is reported, not only
# the first: a run on a Mac takes minutes, and its failures come in groups.
# Usage: packaging/ci/tests.sh [parts]
set -u
parts=${1:-3}
logs=$(mktemp -d)
pids=()
for ((i = 0; i < parts; i++)); do
    # Bash 3.2 (macOS) has no mapfile. No test file has a space in its name.
    files=$(ls tests/test_*.py | awk -v n="$parts" -v i="$i" 'NR % n == i')
    # shellcheck disable=SC2086
    pytest $files -q -rf -p no:cacheprovider >"$logs/$i" 2>&1 &
    pids+=($!)
done
failed=0
for ((i = 0; i < parts; i++)); do
    wait "${pids[$i]}" || failed=1
    echo "== part $((i + 1)) of $parts"
    cat "$logs/$i"
done
exit $failed
