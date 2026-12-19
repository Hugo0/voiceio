#!/bin/sh
# zypper with retries for publish.yml's openSUSE .rpm test, telling a
# repository outage apart from a broken configuration or package.
#
#   zypper-classify.sh tools PKG...   install the test tools
#   zypper-classify.sh rpm FILE       install the .rpm under test
#
# Writes result=ok or result=inconclusive to $GITHUB_OUTPUT (stdout without
# one) and exits 0; exits 1 on a failure that must hold the .rpm back.
# "inconclusive" only for a diagnosed outage: refresh failing, zypper 106
# (a repository skipped) without the packages installed, or a download
# error in zypper's output. Exit 104 (a capability not found) is a
# configuration or dependency error, never an outage. zypper(8) exit codes.
#
# ZYPPER_RETRY_SLEEP: seconds per retry step (default 20; tests use 0).
set -u

mode=${1:-}
[ $# -ge 2 ] || { echo "usage: $0 tools PKG... | rpm FILE" >&2; exit 2; }
shift
case $mode in
    tools) names="$*" ;;
    rpm) names=voiceio ;;
    *) echo "usage: $0 tools PKG... | rpm FILE" >&2; exit 2 ;;
esac
step=${ZYPPER_RETRY_SLEEP:-20}
out=${GITHUB_OUTPUT:-/dev/stdout}
log=$(mktemp)
trap 'rm -f "$log"' EXIT

result() { echo "result=$1" >> "$out"; exit 0; }
fail() { echo "::error title=openSUSE .rpm test::$1"; exit 1; }
installed() { rpm -q $names > /dev/null 2>&1; }
outage_in_log() {
    grep -qiE "download \(curl\) error|not found on medium|timeout exceeded|\
could not resolve host|failed to retrieve|valid metadata not found|\
repository .* is invalid|problem retrieving|connection (refused|timed out)" "$log"
}

why=""
for i in 1 2 3; do
    [ "$i" = 1 ] || sleep $(( (i - 1) * step ))
    if ! zypper -n --gpg-auto-import-keys refresh > "$log" 2>&1; then
        cat "$log"
        why="zypper refresh failed: the repositories could not be reached"
        continue
    fi
    if [ "$mode" = tools ]; then
        zypper -n install $names > "$log" 2>&1
    else
        zypper -n --gpg-auto-import-keys install --allow-unsigned-rpm "$@" > "$log" 2>&1
    fi
    code=$?
    cat "$log"
    case $code in
        0) result ok ;;
        104) fail "zypper could not find a capability (exit 104) installing $names: \
a package name or dependency is wrong, not a mirror outage" ;;
        106)
            # A repository was skipped; what was asked for may still be in.
            if installed; then
                echo "zypper exit 106 (a repository skipped), but $names is installed: going on"
                result ok
            fi
            why="zypper skipped a repository (exit 106) and $names is not installed" ;;
        *)
            if outage_in_log; then
                why="zypper exit $code with a download error: a mirror outage"
            else
                fail "zypper exit $code installing $names, with no sign of a repository outage"
            fi ;;
    esac
done
echo "::warning title=openSUSE .rpm test inconclusive::$why, so the .rpm was not \
tested on openSUSE before upload (Fedora's test still gates it)."
result inconclusive
