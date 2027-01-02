#!/bin/sh
# Packs frugl for a person without a terminal: one file to download and to double-click.
#
#     scripts/pack-app.sh linux target/release/frugl frugl-app-linux-x86_64.tar.gz
#     scripts/pack-app.sh windows target/release/frugl.exe frugl-app.exe
#     scripts/pack-app.sh macos target/release/frugl frugl-app-macos-arm64.dmg
#
# A program whose name starts with frugl-app opens its page without an argument. An archive
# keeps the right to run on Linux, which a plain download loses. The part for macOS has not run
# on a Mac yet. It needs codesign and hdiutil, which every Mac has, and no account.
set -eu
system=$1 program=$2 out=$3
work=$(mktemp -d)
case $system in
linux)
  # The file manager of Ubuntu makes no folder if the file has the name of the archive.
  name=$(basename "$out" .tar.gz)
  cp "$program" "$work/$name"
  chmod 755 "$work/$name"
  tar -czf "$out" -C "$work" "$name"
  ;;
windows)
  cp "$program" "$out"
  ;;
macos)
  app="$work/dmg/frugl.app"
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
  cp "$program" "$app/Contents/MacOS/frugl-app"
  version=$("$program" --version | sed 's/frugl //')
  cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>frugl-app</string>
  <key>CFBundleIdentifier</key><string>io.github.ambujone.frugl</string>
  <key>CFBundleName</key><string>frugl</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>LSUIElement</key><true/>
</dict>
</plist>
EOF
  # The whole folder gets a signature without a name. macOS calls an app without any damaged
  # and gives no way past that.
  codesign --force --sign - "$app"
  codesign --verify --strict "$app"
  ln -s /Applications "$work/dmg/Applications"
  hdiutil create -quiet -volname frugl -srcfolder "$work/dmg" -format UDZO -ov "$out"
  ;;
*)
  echo "pack-app.sh: the first word is linux, windows or macos" >&2
  exit 2
  ;;
esac
ls -l "$out"
