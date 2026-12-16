#!/usr/bin/env bash
# Build dist/stenographist_<version>_all.deb. It holds only Stenographist's own files (about 100 KB). The Python
# libraries and Intel's GPU driver are downloaded per user on first start (firstrun.py), speech models when first
# used; system packages come from apt as dependencies.
#   ./build-deb.sh [version]          (default: the VERSION file)
#   sudo apt install ./dist/stenographist_<version>_all.deb
set -euo pipefail
umask 022
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
cd "$HERE"
PKG=stenographist
VERSION="${1:-$(cat VERSION)}"
HOMEPAGE=https://github.com/streamx3/stenographist
# Maintainer from the builder's own git identity (or DEBFULLNAME / DEBEMAIL), so no address lives in this repo
NAME="${DEBFULLNAME:-$(git config user.name || true)}"
EMAIL="${DEBEMAIL:-$(git config user.email || true)}"
MAINT="${NAME:-Stenographist builder} <${EMAIL:-nobody@localhost}>"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
chmod 755 "$STAGE"
LIB="$STAGE/usr/lib/$PKG"
DOC="$STAGE/usr/share/doc/$PKG"
install -d "$LIB/tools" "$STAGE/usr/bin" "$STAGE/usr/share/applications" "$DOC" "$STAGE/DEBIAN"

install -m644 paths.py dictate.py gui.py firstrun.py downloader.py _env.sh requirements.lock "$LIB/"
install -m755 stenographist stenographist-tuning run.sh convert-model.sh "$LIB/"
install -m644 tools/tuning.py tools/tuning_gui.py tools/compare_models.py tools/review_clips.py \
  tools/reading_script.txt "$LIB/tools/"
ln -s "../lib/$PKG/stenographist" "$STAGE/usr/bin/stenographist"
ln -s "../lib/$PKG/stenographist-tuning" "$STAGE/usr/bin/stenographist-tuning"
install -m644 stenographist.desktop stenographist-tuning.desktop "$STAGE/usr/share/applications/"
install -m644 README.md "$DOC/"

{
  echo "Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/"
  echo "Upstream-Name: $PKG"
  echo "Source: $HOMEPAGE"
  echo
  echo "Files: *"
  echo "Copyright: $(sed -n 's/^Copyright (c) //p' LICENSE)"
  echo "License: MIT"
  sed -n '/^Permission/,$p' LICENSE | sed 's/^$/./; s/^/ /'
} > "$DOC/copyright"
chmod 644 "$DOC/copyright"

cat > "$STAGE/DEBIAN/control" <<CONTROL
Package: $PKG
Version: $VERSION
Architecture: all
Maintainer: $MAINT
Installed-Size: $(du -sk "$STAGE/usr" | cut -f1)
Depends: python3 (>= 3.12), python3 (<< 3.13), python3-venv, python3-gi, python3-gi-cairo, gir1.2-gtk-3.0,
 gir1.2-xapp-1.0, libportaudio2, python3-evdev, ca-certificates
Recommends: libnotify-bin, xdg-utils
Suggests: xdotool
Section: utils
Priority: optional
Homepage: $HOMEPAGE
Description: live offline dictation for X11, Ukrainian and English
 Press Alt+F6 and talk: each phrase is transcribed with Whisper (OpenVINO, on
 an Intel GPU or the CPU) and typed into whatever window has focus. Russian
 output is blocked.
 .
 The package holds only Stenographist itself. On first start it downloads, per
 user, the Python libraries (about 600 MB from PyPI) and Intel's GPU driver
 (about 110 MB from Intel's GitHub, unmodified). Speech models download when
 first used. All of it goes under ~/.local/share/stenographist.
CONTROL

mkdir -p dist
OUT="dist/${PKG}_${VERSION}_all.deb"
dpkg-deb --root-owner-group --build "$STAGE" "$OUT" >/dev/null
echo "built $OUT ($(du -h "$OUT" | cut -f1))"
echo "install:  sudo apt install ./$OUT"
