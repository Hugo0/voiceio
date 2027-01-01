# Distro packages

`build-bundle.sh` lays out `/usr/lib/voiceio` (standalone CPython via uv + `python-voiceio[desktop,tts,sherpa]` + deps) plus `/usr/bin/voiceio` and `/usr/bin/voiceio-toggle`. `.deb`, `.rpm`, and AUR all wrap this tree so distro Python upgrades never break binary wheels; distro `python3` + PyGObject is used only for the IBus engine and tray.

`/usr/lib/voiceio/voiceio-packaged` (`deb`|`rpm`|`aur`) tells voiceio the package manager owns the install (no `~/.local/bin` symlinks, no pip upgrades).

## What goes in

`requirements.txt` lists every bundled Python package with its exact version and SHA-256 sums; the build takes nothing else (`--require-hashes`). Refresh it before a release with `packaging/lock.sh` (it skips versions younger than a week) and read the diff.

## Local builds

```bash
uv build --wheel --out-dir dist

# .deb (Ubuntu 22.04+ / Debian 12+, glibc >= 2.35):
packaging/deb/build-deb.sh dist/python_voiceio-*.whl deb
sudo apt install ./deb/voiceio_*_amd64.deb

# .rpm (Fedora / openSUSE x86_64):
packaging/rpm/build-rpm.sh dist/python_voiceio-*.whl rpm
sudo dnf install ./rpm/voiceio-*.x86_64.rpm

# AUR (updates PKGBUILD + .SRCINFO and pushes):
packaging/aur/update.sh X.Y.Z [pkgrel]
packaging/aur/publish.sh
```

CI (`.github/workflows/publish.yml`) builds the `.deb`, `.rpm` and AUR files on every `v*` tag, then creates the GitHub release once with all of them (published releases are immutable). AUR auto-push runs when `AUR_SSH_PRIVATE_KEY` (`aur` env) and repo variable `AUR_PUBLISH=true` are set.
