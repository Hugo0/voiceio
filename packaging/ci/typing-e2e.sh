#!/bin/sh
# Typing end-to-end test: start a headless display server, then let
# typing_e2e.py type into a real window with each backend and read it back.
#
#   typing-e2e.sh x11       Xvfb + a Tk window: xdotool, clipboard (xclip)
#   typing-e2e.sh wayland   headless sway + foot: wtype, clipboard (wl-copy)
#   typing-e2e.sh bubble    headless sway + foot: the recording bubble (bubble_e2e.py)
#
# Needs: x11 -> Xvfb xdotool xclip python3-tk; wayland -> sway foot wtype
# wl-clipboard; bubble -> sway foot grim, and what bubble_e2e.py lists.
# PYTHON (default python3) must import voiceio.
# Stops only the processes it started.
set -eu

leg=${1:-}
case $leg in
    x11|wayland|bubble) ;;
    *) echo "usage: $0 x11|wayland|bubble" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-python3}
work=$(mktemp -d "${TMPDIR:-/tmp}/voiceio-typing-e2e.XXXXXX")
export TYPING_E2E_DIR="$work"
server=""

cleanup() {
    if [ -n "$server" ]; then
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    rm -rf "$work"
}
trap cleanup EXIT INT TERM

wait_for() {   # wait_for SECONDS TEST...
    n=$(( $1 * 10 )); shift
    while ! "$@" 2>/dev/null; do
        n=$((n - 1))
        [ "$n" -gt 0 ] || return 1
        sleep 0.1
    done
}

if [ "$leg" = x11 ]; then
    # -nolisten tcp: a local socket only. No window manager: the target
    # takes focus itself.
    display=:${TYPING_E2E_DISPLAY:-99}
    Xvfb "$display" -screen 0 1280x800x24 -nolisten tcp >"$work/xvfb.log" 2>&1 &
    server=$!
    export DISPLAY="$display"
    unset WAYLAND_DISPLAY
    if ! wait_for 10 xdotool getmouselocation >/dev/null; then
        echo "Xvfb did not start:" >&2; cat "$work/xvfb.log" >&2; exit 1
    fi
else
    export XDG_RUNTIME_DIR="$work/run"
    mkdir -m 700 "$XDG_RUNTIME_DIR"
    export WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman
    unset DISPLAY WAYLAND_DISPLAY SWAYSOCK
    # No bar, no wallpaper, no Xwayland: an empty output and the target.
    printf 'xwayland disable\noutput * resolution 1280x800\n' >"$work/sway.conf"
    sway --config "$work/sway.conf" >"$work/sway.log" 2>&1 &
    server=$!
    if ! wait_for 15 sh -c 'ls "$XDG_RUNTIME_DIR"/wayland-* "$XDG_RUNTIME_DIR"/sway-ipc.* >/dev/null'; then
        echo "sway did not start:" >&2; cat "$work/sway.log" >&2; exit 1
    fi
    WAYLAND_DISPLAY=$(basename "$(ls "$XDG_RUNTIME_DIR"/wayland-? | head -1)")
    SWAYSOCK=$(ls "$XDG_RUNTIME_DIR"/sway-ipc.* | head -1)
    export WAYLAND_DISPLAY SWAYSOCK
fi

status=0
if [ "$leg" = bubble ]; then
    "$py" "$here/bubble_e2e.py" || status=$?
else
    "$py" "$here/typing_e2e.py" "$leg" || status=$?
fi
if [ "$status" -ne 0 ] && [ "$leg" != x11 ]; then
    echo "--- sway log (tail)"; tail -40 "$work/sway.log"
fi
exit "$status"
