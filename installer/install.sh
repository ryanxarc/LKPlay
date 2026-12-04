#!/bin/sh
# Installs lkplay for the current user only (no sudo). Run from the unpacked folder:  ./install.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/.local/share/lkplay"
APPS="$HOME/.local/share/applications"
mkdir -p "$DEST" "$APPS"
cp "$HERE/lkplay" "$DEST/lkplay"
chmod +x "$DEST/lkplay"

# the launcher: stops an old copy, opens the GUI in its own window, runs the app
cat > "$DEST/start.sh" <<'EOS'
#!/bin/sh
DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${LKPLAY_PORT:-8765}"
LAT="${LKPLAY_LATENCY:-80}"       # audio buffer in ms; raise it if you hear crackling
URL="http://127.0.0.1:$PORT"
pkill -9 -x lkplay 2>/dev/null
sleep 1
(
  sleep 3
  if command -v firefox >/dev/null 2>&1; then firefox --new-window "$URL"
  elif command -v google-chrome >/dev/null 2>&1; then google-chrome --app="$URL"
  elif command -v chromium >/dev/null 2>&1; then chromium --app="$URL"
  elif command -v chromium-browser >/dev/null 2>&1; then chromium-browser --app="$URL"
  else xdg-open "$URL"
  fi
) &
exec "$DIR/lkplay" run --no-browser --port "$PORT" --latency "$LAT" >> /tmp/lkplay.log 2>&1
EOS
chmod +x "$DEST/start.sh"

cat > "$APPS/lkplay.desktop" <<EOD
[Desktop Entry]
Type=Application
Name=lkplay
Comment=Launchkey synth, looper sync and keyboard lessons
Exec=$DEST/start.sh
Terminal=false
Categories=AudioVideo;Audio;Midi;
EOD
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" 2>/dev/null || true

echo "Installed. Look for 'lkplay' in your applications menu."
echo "Your saved songs and settings live in ~/.config/lkplay (the uninstaller leaves them alone)."
