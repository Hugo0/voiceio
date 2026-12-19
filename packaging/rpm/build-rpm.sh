#!/usr/bin/env bash
# Build voiceio-<version>-1.x86_64.rpm from a voiceio wheel.
#
#   packaging/rpm/build-rpm.sh dist/python_voiceio-X.Y.Z-py3-none-any.whl OUTDIR
#
# One package for Fedora and openSUSE: it bundles its own Python (see
# ../build-bundle.sh), so it does not depend on the distro's python3 version.
# The one extension compiled here (evdev) links the build system's glibc, so
# build on an older Fedora (CI pins one); the spec's `Requires: glibc >=` is
# the newest GLIBC_ symbol version any bundled binary needs, read from the tree.
#
# Needs: uv, gcc, glibc-devel, kernel-headers, binutils, rpm-build, portaudio
# (for the bundle's smoke test).
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 WHEEL OUTDIR" >&2
    exit 2
fi
wheel=$(realpath "$1")
outdir=$(realpath -m "$2")
here=$(dirname "$(realpath "$0")")

version=$(basename "$wheel" | cut -d- -f2)
release=${RPM_RELEASE:-1}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
root="$work/root"

"$here/../build-bundle.sh" "$root" "$wheel" rpm

lic="$root/usr/share/licenses/voiceio"
mkdir -p "$lic"
cp "$here/../../LICENSE" "$lic/LICENSE"
cp "$here/../deb/copyright" "$lic/copyright"
chmod -R u+rwX,go+rX,go-w "$root"

# GLIBC_2.x tags appear in binaries only as the versions they need (nothing
# bundled defines glibc symbols), so the newest one is the floor.
glibc=$({ find "$root/usr/lib/voiceio" -type f \( -name '*.so*' -o -path '*/bin/*' \) -print0 |
    xargs -0 grep -aoh 'GLIBC_2\.[0-9]*' || true; } | sort -uV | tail -n1 | sed 's/GLIBC_//')
[[ -n "$glibc" ]] || { echo "error: no GLIBC_ version found in the bundle" >&2; exit 1; }

spec="$work/voiceio.spec"
sed -e "s/@VERSION@/$version/" \
    -e "s/@RELEASE@/$release/" \
    -e "s/@GLIBC@/$glibc/" \
    "$here/voiceio.spec.in" > "$spec"

rpmbuild -bb --target x86_64 \
    --define "_topdir $work/rpmbuild" \
    --define "voiceio_root $root" \
    "$spec"

mkdir -p "$outdir"
rpm="$outdir/voiceio-${version}-${release}.x86_64.rpm"
mv "$work"/rpmbuild/RPMS/x86_64/voiceio-*.rpm "$rpm"
rpm -qip "$rpm"
rpm -qp --requires "$rpm"
echo "built $rpm"
