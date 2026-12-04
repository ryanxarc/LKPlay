#!/bin/sh
# Removes the program and menu entry. Your settings and lessons in ~/.config/lkplay are kept.
pkill -x lkplay 2>/dev/null
rm -rf "$HOME/.local/share/lkplay"
rm -f "$HOME/.local/share/applications/lkplay.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$HOME/.local/share/applications" 2>/dev/null || true
echo "lkplay removed."
