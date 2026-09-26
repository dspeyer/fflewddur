#!/bin/sh
#
# Build a .deb of Fflewddur.
#
# Everything here is staged by hand and handed to dpkg-deb, rather than gone
# through debhelper: the package is one architecture-independent Python tree
# plus a launcher, a desktop file, an icon and a man page, and the whole of
# what debhelper would do for that fits legibly in this file.  The only build
# dependency is dpkg-deb itself.
#
# Usage: packaging/build-deb.sh [options]
#   --revision N       Debian revision, default 1
#   --output-dir DIR   where to leave the .deb, default dist/
#   --maintainer S     "Name <email>" recorded in the package
#   --keep             leave the staging tree for inspection
#   --help
#
set -eu

PROJECT=$(cd "$(dirname "$0")/.." && pwd)
PACKAGING="$PROJECT/packaging"

PACKAGE=fflewddur
REVISION=1
OUTPUT_DIR="$PROJECT/dist"
MAINTAINER="Daniel Speyer <dspeyer@gmail.com>"
KEEP=no

while [ $# -gt 0 ]; do
    case "$1" in
        --revision)   REVISION=$2; shift 2 ;;
        --output-dir) OUTPUT_DIR=$2; shift 2 ;;
        --maintainer) MAINTAINER=$2; shift 2 ;;
        --keep)       KEEP=yes; shift ;;
        --help|-h)    sed -n '3,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)            echo "$0: unknown option $1" >&2; exit 2 ;;
    esac
done

command -v dpkg-deb >/dev/null 2>&1 || {
    echo "$0: dpkg-deb is not installed (apt install dpkg-dev)" >&2
    exit 1
}

# The version lives in one place, the source, and is read from it rather than
# repeated here where it would drift.
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$PROJECT/$PACKAGE/__init__.py")
[ -n "$VERSION" ] || { echo "$0: no __version__ in $PACKAGE/__init__.py" >&2; exit 1; }
FULL_VERSION="$VERSION-$REVISION"

STAGE=$(mktemp -d "${TMPDIR:-/tmp}/fflewddur-deb.XXXXXX")
# mktemp makes it 0700, and dpkg-deb records the root's mode as given.
chmod 755 "$STAGE"
cleanup() {
    if [ "$KEEP" = yes ]; then
        echo "staging tree left at $STAGE"
    else
        rm -rf "$STAGE"
    fi
}
trap cleanup EXIT

say() { printf '  %s\n' "$*"; }
echo "Building $PACKAGE $FULL_VERSION"

# ---------------------------------------------------------------- the files

install -d -m 755 \
    "$STAGE/DEBIAN" \
    "$STAGE/usr/bin" \
    "$STAGE/usr/lib/python3/dist-packages" \
    "$STAGE/usr/share/applications" \
    "$STAGE/usr/share/icons/hicolor/scalable/apps" \
    "$STAGE/usr/share/man/man1" \
    "$STAGE/usr/share/doc/$PACKAGE"

# The Python package.  Copied rather than built: it is pure Python with no
# extensions, and dist-packages is where a distro package belongs (pip's
# site-packages is for pip, and mixing them is how you get two Fflewddurs).
say "python package"
tar -C "$PROJECT" -cf - \
    --exclude='__pycache__' --exclude='*.py[co]' "$PACKAGE" \
    | tar -C "$STAGE/usr/lib/python3/dist-packages" -xf -

say "launcher"
cat > "$STAGE/usr/bin/$PACKAGE" <<'LAUNCHER'
#!/usr/bin/python3
"""Fflewddur, installed."""

import sys

from fflewddur.app import main

if __name__ == "__main__":
    sys.exit(main(sys.argv))
LAUNCHER
chmod 755 "$STAGE/usr/bin/$PACKAGE"

say "desktop file, icon, man page"
install -m 644 "$PACKAGING/fflewddur.desktop" \
    "$STAGE/usr/share/applications/org.fflewddur.Fflewddur.desktop"
install -m 644 "$PACKAGING/fflewddur.svg" \
    "$STAGE/usr/share/icons/hicolor/scalable/apps/org.fflewddur.Fflewddur.svg"
sed "s/@VERSION@/$VERSION/" "$PACKAGING/fflewddur.1" \
    > "$STAGE/usr/share/man/man1/$PACKAGE.1"
gzip -9n "$STAGE/usr/share/man/man1/$PACKAGE.1"
chmod 644 "$STAGE/usr/share/man/man1/$PACKAGE.1.gz"

say "documentation"
install -m 644 "$PACKAGING/copyright" "$STAGE/usr/share/doc/$PACKAGE/copyright"
install -m 644 "$PROJECT/README.md" "$STAGE/usr/share/doc/$PACKAGE/README.md"
gzip -9n "$STAGE/usr/share/doc/$PACKAGE/README.md"
# A changelog is not optional in a Debian package, even a small one.
cat > "$STAGE/usr/share/doc/$PACKAGE/changelog.Debian" <<CHANGELOG
$PACKAGE ($FULL_VERSION) unstable; urgency=low

  * Package built from the working tree by packaging/build-deb.sh.

 -- $MAINTAINER  $(date -R)
CHANGELOG
gzip -9n "$STAGE/usr/share/doc/$PACKAGE/changelog.Debian"
chmod 644 "$STAGE/usr/share/doc/$PACKAGE/changelog.Debian.gz"

# ------------------------------------------------------------- the metadata

say "maintainer scripts"
for script in postinst prerm postrm; do
    install -m 755 "$PACKAGING/$script" "$STAGE/DEBIAN/$script"
done

# Installed-Size is in kibibytes, and is what apt shows before you agree.
SIZE=$(du -ks "$STAGE/usr" | cut -f1)

say "control"
cat > "$STAGE/DEBIAN/control" <<CONTROL
Package: $PACKAGE
Version: $FULL_VERSION
Section: sound
Priority: optional
Architecture: all
Maintainer: $MAINTAINER
Installed-Size: $SIZE
Depends: python3 (>= 3.10),
 python3-gi,
 python3-gi-cairo,
 python3-cairo,
 gir1.2-gtk-3.0,
 hicolor-icon-theme,
 python3-numpy,
 python3-soundfile
Recommends: python3-scipy
Suggests: lilypond, libportaudio2
Description: audio editor built around a spectrogram
 Fflewddur is a GTK audio editor whose main view is a constant-Q spectrogram
 rather than a waveform: the whole file is analysed once on load, so scrolling
 and zooming cost nothing. The waveform is the optional second opinion.
 .
 Besides the ordinary cutting, pasting and effects, it can read a melody out
 of the analysis, let you correct the notes by dragging them, play them back
 as tones to check the reading against the recording, and write them out as a
 LilyPond score.
 .
 Files are read and written through libsndfile: WAV, FLAC, AIFF, Ogg Vorbis,
 Opus and others. Reading MP3 needs libsndfile 1.1 or newer, which bookworm
 has and older releases may not; without it MP3s simply refuse to open and
 everything else is unaffected, so it is not made a hard dependency.
 .
 Audio output is optional and is not packaged: Debian has no sounddevice
 package, so for sound install libportaudio2 and then sounddevice from PyPI
 (pip install --user sounddevice). Without it Fflewddur still runs and the
 playhead still moves, in silence; Help > System Information says so and why.
 Installing python3-scipy makes the analysis several times faster.
 .
 Named for Fflewddur Fflam, the bard of Prydain whose harp strings snapped
 whenever he stretched the truth, and for the FFT.
CONTROL

# md5sums covers everything shipped, so dpkg --verify and debsums can tell
# whether a file has been edited since.
say "md5sums"
( cd "$STAGE" && find usr -type f -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 md5sum > DEBIAN/md5sums )
chmod 644 "$STAGE/DEBIAN/md5sums" "$STAGE/DEBIAN/control"

# Permissions, uniformly: dpkg-deb records whatever it is given, and a stray
# 664 from the working tree becomes a stray 664 on every machine.
find "$STAGE/usr" -type d -exec chmod 755 {} +
find "$STAGE/usr" -type f -exec chmod 644 {} +
chmod 755 "$STAGE/usr/bin/$PACKAGE"

# ---------------------------------------------------------------- build it

mkdir -p "$OUTPUT_DIR"
DEB="$OUTPUT_DIR/${PACKAGE}_${FULL_VERSION}_all.deb"

# --root-owner-group gives every file root:root without needing fakeroot; it
# has been in dpkg since 1.19, and fakeroot is the fallback for older ones.
if dpkg-deb --help 2>&1 | grep -q -- --root-owner-group; then
    dpkg-deb --root-owner-group --build "$STAGE" "$DEB" >/dev/null
elif command -v fakeroot >/dev/null 2>&1; then
    fakeroot dpkg-deb --build "$STAGE" "$DEB" >/dev/null
else
    echo "$0: need dpkg-deb >= 1.19 or fakeroot" >&2
    exit 1
fi

# A dependency that is not in the archive can never be satisfied, and reads
# as plausible right up until someone tries to install.  Checked here because
# that is exactly how an unsatisfiable python3-sounddevice got written down.
if command -v apt-cache >/dev/null 2>&1; then
    MISSING=
    for dep in $(awk '
            /^(Depends|Recommends|Suggests):/ { field = 1; sub(/^[A-Za-z]+:/, "") }
            /^[A-Za-z-]+:/ && !/^(Depends|Recommends|Suggests):/ { field = 0 }
            field { print }
        ' "$STAGE/DEBIAN/control" \
        | tr ',' '\n' \
        | sed 's/(.*)//; s/[[:space:]]//g' \
        | grep -v '^$'); do
        apt-cache show "$dep" >/dev/null 2>&1 || MISSING="$MISSING $dep"
    done
    if [ -n "$MISSING" ]; then
        echo "  WARNING: not in this machine's apt sources:$MISSING" >&2
        echo "  (fine if you are building for a different suite)" >&2
    else
        say "dependencies all exist in apt"
    fi
fi

echo "Built $DEB"
ls -l "$DEB" | awk '{printf "  %s bytes\n", $5}'

if command -v lintian >/dev/null 2>&1; then
    echo "lintian:"
    lintian --no-tag-display-limit "$DEB" || true
else
    echo "  (install lintian to check the package against Debian policy)"
fi
