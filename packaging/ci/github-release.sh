#!/usr/bin/env bash
# Gather what a GitHub release gets, and write its notes.
#   github-release.sh <tag> <built> <out>
# <built> holds publish.yml's artifacts, one folder each: dist and deb (both
# required), rpm (only when RPM_OK=true: it passed its install tests), aur.
# Leaves the files in <out>/files and the text in <out>/notes.md.
# The release is created once, with everything in it: published releases are
# immutable, so nothing can be added or replaced later.
set -euo pipefail
tag=$1 built=$2 out=$3
mkdir -p "$out/files"
cp "$built"/dist/* "$built"/deb/*.deb "$out/files/"
packages="Debian / Ubuntu (22.04+): download \`voiceio_*.deb\` below, then
\`sudo apt install ./voiceio_*.deb && voiceio setup\`. To upgrade, install
the newer .deb the same way."
if [ "${RPM_OK:-}" = true ]; then
  cp "$built"/rpm/*.rpm "$out/files/"
  packages="$packages

Fedora / openSUSE (x86_64): download \`voiceio-*.x86_64.rpm\` below, then
\`sudo dnf install ./voiceio-*.x86_64.rpm && voiceio setup\` (openSUSE:
\`sudo zypper install --allow-unsigned-rpm ./voiceio-*.x86_64.rpm\`). To
upgrade, install the newer .rpm the same way."
else
  echo "::warning title=No .rpm::The .rpm was not built or failed its install test; $tag goes out without it."
fi
if [ -d "$built/aur" ]; then
  cp "$built"/aur/{PKGBUILD,SRCINFO} "$out/files/"
else
  echo "::warning title=No PKGBUILD::$tag goes out without the AUR files."
fi
cat > "$out/notes.md" <<NOTES
## Install

\`\`\`bash
pipx install 'python-voiceio[desktop,sherpa]'
voiceio setup
\`\`\`

$packages

See the README for other distros and NixOS. Coming from 0.9.x? Read
[UPGRADING.md](https://github.com/Hugo0/voiceio/blob/$tag/UPGRADING.md).

## SHA-256

\`\`\`
$(cd "$out/files" && sha256sum -- *)
\`\`\`
NOTES
