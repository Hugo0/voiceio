#!/bin/sh
# voiceio installer: picks the right package for this machine and installs it.
#
#   curl -fsSL https://voiceio.dev/install.sh | sh
#   curl -fsSL https://voiceio.dev/install.sh | sh -s -- --dry-run
#   curl -fsSL https://voiceio.dev/install.sh | sh -s -- --version v1.25.0
#
# Debian/Ubuntu (x86_64): the .deb from the latest GitHub release.
# Fedora/RHEL/openSUSE (x86_64): the .rpm from the latest release, if it has one.
# Arch family: the AUR package via yay or paru (whichever is installed), if
# the AUR has it; the helper shows you the PKGBUILD and asks before building.
# Anything else, or when none of the above applies: uv tool / pipx.
# Release files are checked against the SHA-256 GitHub publishes for them.
# The only network reads: api.github.com, aur.archlinux.org, the download.
#
# Environment: VOICEIO_DRY_RUN=1 (same as --dry-run), VOICEIO_VERSION=vX.Y.Z
# (same as --version), VOICEIO_NO_VERIFY=1 (install a release file GitHub
# gives no checksum for). For tests only, honoured with VOICEIO_TEST_HOOKS=1:
# VOICEIO_OS_RELEASE, VOICEIO_RELEASE_JSON, VOICEIO_AUR_JSON, VOICEIO_UNAME_S,
# VOICEIO_UNAME_M, VOICEIO_ASSET_WAIT (seconds between retries for a package a
# new release doesn't have yet), VOICEIO_NOW (epoch seconds).
#
# Everything is inside main(), called on the last line inside { ...; }: if
# the download is cut short anywhere, even inside that line, the shell sees an
# unfinished function or brace group and runs nothing.
set -eu

main() {
if [ "${VOICEIO_TEST_HOOKS:-0}" != 1 ]; then
  unset VOICEIO_OS_RELEASE VOICEIO_RELEASE_JSON VOICEIO_AUR_JSON VOICEIO_UNAME_S VOICEIO_UNAME_M \
    VOICEIO_ASSET_WAIT VOICEIO_NOW
  PROTO='=https'
else
  PROTO='=https,file'  # the tests serve release files from disk
fi

REPO=Hugo0/voiceio
PYPKG='python-voiceio[desktop,sherpa]'   # what the packages carry: sherpa runs Parakeet
DRY=${VOICEIO_DRY_RUN:-0}
VERSION=${VOICEIO_VERSION:-}
TMP=
FETCH_MAX=
RELEASE=   # the release JSON, read once (never an inherited variable)

say() { printf '==> %s\n' "$*"; }
die() { printf 'voiceio install: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --version) [ $# -gt 1 ] || die "--version needs a tag, e.g. --version v1.25.0"; VERSION=$2; shift ;;
    --version=*) VERSION=${1#--version=} ;;
    -h|--help) echo "usage: install.sh [--dry-run] [--version vX.Y.Z]  (piped: curl -fsSL https://voiceio.dev/install.sh | sh -s -- --dry-run)"; exit 0 ;;
    *) die "unknown option: $1 (try --dry-run)" ;;
  esac
  shift
done
case $VERSION in
  '') ;;
  v[0-9]*) ;;
  [0-9]*) VERSION=v$VERSION ;;
  *) die "--version wants a release tag like v1.25.0, not: $VERSION" ;;
esac
case $VERSION in *[!A-Za-z0-9._-]*) die "--version wants a release tag like v1.25.0, not: $VERSION" ;; esac
# A pinned release pins the Python package too, not just the .deb/.rpm.
[ -z "$VERSION" ] || PYPKG="$PYPKG==${VERSION#v}"
[ "$DRY" = 1 ] && say "dry run: printing the steps, changing nothing"

# Show a command, then run it, unless this is a dry run. Its stdin is
# /dev/null so it can't read the rest of this script from the curl pipe.
run() {
  line=
  for a in "$@"; do
    case $a in
      *[!A-Za-z0-9_./:@=+-]*) line="$line '$a'" ;;
      *) line="$line $a" ;;
    esac
  done
  printf '  $%s\n' "$line"
  [ "$DRY" = 1 ] || "$@" </dev/null
}

# Which download client can be used: curl, or empty. Not wget: GNU wget's
# --https-only applies to recursive downloads only, so a redirect could still
# drop to plain HTTP, and BusyBox wget has no such option at all. curl's
# --proto holds every hop, redirects included, to HTTPS.
fetch_client() {
  if command -v curl >/dev/null 2>&1; then echo curl; fi
}

# fetch URL [FILE]. With $FETCH_MAX set (seconds), one attempt is cut off
# after that long (curl --max-time: the whole transfer).
fetch() {
  case $(fetch_client) in
    curl)
      if [ $# -gt 1 ] && [ -n "${PROGRESS:-}" ] && [ -t 2 ]; then
        curl -fL --progress-bar --proto "$PROTO" --tlsv1.2 -o "$2" "$1"
      elif [ $# -gt 1 ]; then curl -fsSL --proto "$PROTO" --tlsv1.2 ${FETCH_MAX:+--max-time "$FETCH_MAX"} -o "$2" "$1"
      else curl -fsSL --proto "$PROTO" --tlsv1.2 ${FETCH_MAX:+--max-time "$FETCH_MAX"} "$1"; fi ;;
    *)
      if command -v wget >/dev/null 2>&1; then
        die "wget can't be held to HTTPS across redirects; install curl and run this again"
      fi
      die "needs curl; install it and run this again" ;;
  esac
}

cleanup() { [ -z "$TMP" ] || rm -rf "$TMP"; }
trap cleanup EXIT
trap 'exit 130' INT TERM

# ---- what machine is this -------------------------------------------------
OS=${VOICEIO_UNAME_S:-$(uname -s)}
ARCH=${VOICEIO_UNAME_M:-$(uname -m)}
ID='' ID_LIKE='' pm='' aur=''
OSREL=${VOICEIO_OS_RELEASE:-/etc/os-release}
if [ "$OS" = Linux ] && [ -r "$OSREL" ]; then
  ID=$(sed -n 's/^ID=//p' "$OSREL" | tr -d '"' | head -n1)
  ID_LIKE=$(sed -n 's/^ID_LIKE=//p' "$OSREL" | tr -d '"' | head -n1)
fi
say "system: $OS $ARCH${ID:+, $ID}${ID_LIKE:+ (like: $ID_LIKE)}"

family=other
if [ "$OS" = Linux ]; then
  for w in $ID $ID_LIKE; do
    case $w in
      debian|ubuntu) family=deb; break ;;
      fedora|rhel|centos|rocky|almalinux) family=rpm; pm=dnf; break ;;
      suse|opensuse|opensuse-*|sles) family=rpm; pm=zypper; break ;;
      arch) family=arch; break ;;
    esac
  done
fi
[ "$ARCH" = x86_64 ] || family=other  # the .deb, .rpm and AUR package are x86_64 only

# The first Python 3 minor onnxruntime has no wheels for: 3.15, and 3.14 on an
# Intel Mac, where 1.23.2 was its last release.
case $OS-$ARCH in
  Darwin-x86_64) py_below=14 on_intel=' on an Intel Mac' ;;
  *) py_below=15 on_intel= ;;
esac
pyrange=">=3.11,<3.$py_below"

# ---- release files --------------------------------------------------------
release_json() {
  if [ -n "${VOICEIO_RELEASE_JSON:-}" ]; then cat "$VOICEIO_RELEASE_JSON"
  elif [ -n "$VERSION" ]; then fetch "https://api.github.com/repos/$REPO/releases/tags/$VERSION"
  else fetch "https://api.github.com/repos/$REPO/releases/latest"; fi
}

# Print "URL DIGEST" for the first asset whose download URL matches the
# regex $1 (DIGEST is "-" when GitHub gives none). In the API's JSON each
# asset's "digest" comes before its "browser_download_url"; if that order
# ever changed, the digest would be wrong and the check below would fail
# closed, never pass a bad file.
find_asset() {
  printf '%s\n' "$RELEASE" | tr ',' '\n' | RE=$1 awk '
    /"digest":/ { d = $0; sub(/.*"digest": *"?/, "", d); sub(/".*/, "", d) }
    /"browser_download_url":/ {
      u = $0; sub(/.*"browser_download_url": *"/, "", u); sub(/".*/, "", u)
      if (u ~ ENVIRON["RE"]) { if (d == "" || d == "null") d = "-"; print u, d; exit }
      d = ""
    }'
}

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

read_release() {
  RELEASE=$(release_json) || die "could not read the ${VERSION:-latest} release from GitHub"
}

# Epoch seconds now (VOICEIO_NOW only sets the release's age, never this).
now_s() { date -u +%s; }

# Seconds since the release was published; empty when unknown.
release_age() {
  ts=$(printf '%s\n' "$RELEASE" | tr ',' '\n' | sed -n 's/.*"published_at": *"\([0-9-]*\)T\([0-9:]*\)Z".*/\1 \2/p' | head -n1)
  [ -n "$ts" ] || return 0
  then_s=$(date -u -d "$ts" +%s 2>/dev/null) || return 0
  now_s=${VOICEIO_NOW:-$(date -u +%s)}
  echo $((now_s - then_s))
}

# Set $asset to "URL DIGEST" for the release file matching $1; false if none.
# A release under 30 minutes old may still be uploading its packages (they
# are built after the release is created), and an asset whose upload hasn't
# finished has no digest yet: look again for up to ~2 minutes, all told.
# A failed look is retried too; the checksum check itself never relaxes.
pick_asset() {
  [ -n "$RELEASE" ] || read_release
  asset=$(find_asset "$1")
  asset_ready && return 0
  age=$(release_age)
  if [ -z "$age" ] || [ "$age" -ge 1800 ]; then
    [ -n "$asset" ] || return 1; return 0   # an old release: what it has is all it gets
  fi
  wait=${VOICEIO_ASSET_WAIT:-15}
  if [ "$DRY" = 1 ]; then
    say "this release is ${age}s old and its package isn't uploaded yet (dry run: a real run waits up to 2 minutes for it)"
    [ -n "$asset" ] || return 1; return 0
  fi
  say "this release is ${age}s old and its package isn't uploaded yet; waiting up to 2 minutes for it"
  # Every nap ends at least $reserve seconds before the deadline, so the last
  # look still has time for its request; the nap that has to be cut short to
  # keep that reserve comes before the final look. Each request is cut off
  # at the time that is left.
  deadline=$(($(now_s) + 120)) reserve=10
  tries=0 final=0
  while [ "$tries" -lt 8 ] && [ "$final" = 0 ]; do
    tries=$((tries + 1))
    room=$((deadline - reserve - $(now_s)))
    nap=$wait
    if [ "$room" -lt "$nap" ]; then
      final=1
      nap=$room
      [ "$nap" -gt 0 ] || nap=0
    fi
    sleep "$nap"
    left=$((deadline - $(now_s)))
    [ "$left" -gt 0 ] || break
    if json=$(FETCH_MAX=$left; release_json 2>/dev/null); then
      RELEASE=$json
      asset=$(find_asset "$1")
      asset_ready && return 0
    else
      say "could not read the release from GitHub; trying again"
    fi
  done
  [ -n "$asset" ] || return 1; return 0   # no digest yet: install_asset refuses it
}

# Is $asset there with its digest (or is checking switched off)?
asset_ready() {
  [ -n "$asset" ] && { [ "${asset#* }" != - ] || [ "${VOICEIO_NO_VERIFY:-0}" = 1 ]; }
}

# Download $asset, check its sha256, install it with the given command (the
# file path is appended).
install_asset() {
  url=${asset% *} digest=${asset#* }
  file=${url##*/}
  if [ "$digest" = - ] && [ "${VOICEIO_NO_VERIFY:-0}" != 1 ]; then
    die "GitHub gives no checksum for $file, so it can't be verified. Set VOICEIO_NO_VERIFY=1 to install it anyway."
  fi
  say "downloading voiceio (about 230 MB): $url"
  if [ "$DRY" = 1 ]; then
    printf '  (dry run: would check sha256 against %s)\n' "$digest"
  else
    TMP=$(mktemp -d)
    chmod 755 "$TMP"  # apt's _apt user must be able to read the file
    PROGRESS=1 fetch "$url" "$TMP/$file" || die "download failed: $url"
    if [ "$digest" = - ]; then
      say "not verified (VOICEIO_NO_VERIFY=1)"
    else
      got=$(sha256 "$TMP/$file")
      [ "sha256:$got" = "$digest" ] || die "checksum mismatch for $file: got sha256:$got, expected $digest. Nothing was installed."
      say "sha256 ok: $got"
    fi
  fi
  if [ "$(id -u)" = 0 ]; then
    say "installing $file"
    run "$@" "${TMP:-.}/$file"
  else
    command -v sudo >/dev/null 2>&1 || [ "$DRY" = 1 ] || die "needs sudo (or root) to install $file"
    say "installing $file (with sudo, because the system package manager needs root)"
    run sudo "$@" "${TMP:-.}/$file"
  fi
}

# Does the AUR have voiceio? Sets $aur to yes, no, or unknown (no curl, the
# query failed, or the RPC answered with an error, which also carries
# "resultcount":0): "unknown" is never reported as "no".
aur_lookup() {
  if [ -n "${VOICEIO_AUR_JSON:-}" ]; then aur_json=$(cat "$VOICEIO_AUR_JSON") || aur_json=
  elif [ -n "$(fetch_client)" ]; then
    aur_json=$(fetch 'https://aur.archlinux.org/rpc/v5/info?arg[]=voiceio' 2>/dev/null) || aur_json=
  else
    aur_json=
  fi
  if printf '%s\n' "$aur_json" | grep -q '"type": *"error"'; then aur=unknown; return 0; fi
  case $aur_json in
    *'"resultcount":'*)
      if printf '%s\n' "$aur_json" | grep -q '"resultcount": *[1-9]'; then aur=yes; else aur=no; fi ;;
    *) aur=unknown ;;
  esac
}

python_route() {
  say "installing the Python package $PYPKG"
  if [ "$OS" = Linux ]; then
    say "note: this builds evdev and needs a C compiler, Python headers, PortAudio and IBus;"
    say "      if it fails, install those (https://github.com/Hugo0/voiceio/blob/main/INSTALL.md) and run this again"
  fi
  if command -v uv >/dev/null 2>&1; then
    # uv fetches a usable Python if needed.
    run uv tool install --python "$pyrange" "$PYPKG"
  elif command -v pipx >/dev/null 2>&1; then
    # The Python pipx would take: its own, which may be newer than python3.
    py=$(pipx environment --value PIPX_DEFAULT_PYTHON 2>/dev/null || true)
    [ -x "$py" ] || py=$(command -v python3 || true)
    if [ -n "$py" ] && "$py" -c "import sys; sys.exit(sys.version_info < (3, $py_below))" 2>/dev/null; then
      best=python3.$((py_below - 1))
      if [ "$OS" = Darwin ]; then how="brew install python@${best#python}"
      else how="Fedora: sudo dnf install $best $best-devel"; fi
      command -v "$best" >/dev/null 2>&1 \
        || die "pipx uses Python 3.$py_below+, which onnxruntime has no wheels for yet$on_intel. Install $best ($how), then run this again."
      run pipx install --python "$best" "$PYPKG"
    else
      run pipx install "$PYPKG"
    fi
  elif [ "$OS" = Darwin ]; then
    again=
    [ -z "$VERSION" ] || again=" --version $VERSION"
    [ "$DRY" != 1 ] || again="$again --dry-run"
    cat <<EOF

voiceio needs one helper first: uv, a free tool that installs Python programs.

  1. Copy this line into this window and press Return:
       curl -LsSf https://astral.sh/uv/install.sh | sh
  2. Open a new Terminal window and run the voiceio line again:
       curl -fsSL https://voiceio.dev/install.sh | sh${again:+ -s --$again}

If macOS offers to install "Command Line Developer Tools", say yes.
EOF
    exit 1
  else
    cat <<'EOF'
voiceio install: neither uv nor pipx is installed. Install one, then run this again:
  uv:   curl -LsSf https://astral.sh/uv/install.sh | sh
  pipx: your package manager's pipx (apt/dnf install pipx, pacman -S python-pipx, brew install pipx)
EOF
    exit 1
  fi
  return 0
}

# ---- an existing install -------------------------------------------------
if existing=$(command -v voiceio 2>/dev/null); then
  case $family:$existing in
    deb:/usr/bin/voiceio|rpm:/usr/bin/voiceio) say "upgrading the packaged voiceio at $existing" ;;
    *)
      if [ -n "$VERSION" ]; then
        # A pin asks for one exact release: say so if this isn't it.
        have=$("$existing" --version 2>/dev/null </dev/null | sed -n 's/^voiceio //p' | head -n1) || have=
        if [ "v$have" = "$VERSION" ]; then say "voiceio $VERSION is already installed at $existing"; exit 0; fi
        die "voiceio ${have:-of another version} is already installed at $existing, not $VERSION. To replace it with $VERSION: uv tool install --python '$pyrange' '$PYPKG'  (pipx: pipx install --force '$PYPKG')"
      fi
      say "voiceio is already installed at $existing. Finish or repeat its setup with: voiceio setup. Upgrade it with: voiceio upgrade"; exit 0 ;;
  esac
fi

# ---- install --------------------------------------------------------------
case $family in
  deb)
    pick_asset 'voiceio_[^/]*_amd64\.deb$' || die "the ${VERSION:-latest} release has no .deb; see https://github.com/$REPO#install"
    install_asset apt-get install -y ;;
  rpm)
    if [ "$pm" = zypper ]; then set -- zypper --non-interactive install --allow-unsigned-rpm
    else set -- dnf install -y; fi
    if pick_asset 'voiceio-[^/]*\.x86_64\.rpm$'; then install_asset "$@"
    elif [ -n "${age:-}" ] && [ "$age" -lt 1800 ] && [ "$DRY" != 1 ]; then
      # A fresh release still uploading: don't swap in the unchecked PyPI
      # route for the package this system should get.
      die "the ${VERSION:-latest} release is still uploading its .rpm. Try again in a few minutes."
    else say "the ${VERSION:-latest} release has no .rpm; using the Python package instead"; python_route; fi ;;
  arch)
    helper=
    for h in yay paru; do command -v "$h" >/dev/null 2>&1 && { helper=$h; break; }; done
    if [ -n "$VERSION" ]; then
      # The AUR serves only its current PKGBUILD: it can't install a pinned release.
      say "the AUR can't install a pinned release ($VERSION); using the Python package instead"
      python_route
    elif [ -n "$helper" ] && aur_lookup && [ "$aur" = yes ]; then
      if [ "$DRY" != 1 ] && ! ( true </dev/tty ) 2>/dev/null; then
        die "no terminal to review the PKGBUILD in, so nothing was installed. Run this yourself: $helper -S voiceio"
      fi
      say "installing the AUR package with $helper: review the PKGBUILD it shows you; it asks for sudo itself"
      printf '  $ %s -S voiceio\n' "$helper"
      [ "$DRY" = 1 ] || "$helper" -S voiceio </dev/tty
    elif [ -n "$helper" ] && [ "$aur" = unknown ]; then
      if [ -z "$(fetch_client)" ]; then why="no curl to ask it with"
      else why="the lookup failed"; fi
      say "could not ask the AUR whether it has voiceio ($why); using the Python package instead"
      say "(for the AUR package instead, run: $helper -S voiceio)"
      python_route
    else
      say "${helper:-no AUR helper (yay/paru) found}${helper:+: no voiceio package on the AUR}; using the Python package instead"
      python_route
    fi ;;
  *) python_route ;;
esac

# ---- first-run setup ------------------------------------------------------
if [ "$DRY" = 1 ]; then say "then: voiceio setup"; exit 0; fi
# With uv from Homebrew, voiceio lands in a folder that may not be on PATH, and
# only setup adds it: until then it runs by its full path.
voiceio=
if command -v voiceio >/dev/null 2>&1; then voiceio=voiceio
else
  for dir in "$(uv tool dir --bin 2>/dev/null || true)" "${HOME:-}/.local/bin"; do
    if [ -n "$dir" ] && [ -x "$dir/voiceio" ]; then voiceio=$dir/voiceio; break; fi
  done
fi
if [ -t 1 ] && ( true </dev/tty ) 2>/dev/null && [ -n "$voiceio" ]; then
  say "running: $voiceio setup"
  "$voiceio" setup </dev/tty
else
  say "installed. Now run: ${voiceio:-voiceio} setup"
  [ -n "$voiceio" ] || say "(open a new shell first if 'voiceio' is not found: ~/.local/bin may not be on PATH yet)"
fi
}

{ main "$@"; }
