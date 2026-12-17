#!/usr/bin/env bash
# Install (or reinstall) the hourly post-match job (includes auto_parse) as a launchd agent for this user.
# Remove with:  launchctl bootout gui/$(id -u)/com.dotawise.postmatch && rm ~/Library/LaunchAgents/com.dotawise.postmatch.plist
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
UV="$(command -v uv)"
LABEL=com.dotawise.postmatch
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
mkdir -p "$REPO/data/logs" "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array>
    <string>$UV</string><string>run</string><string>--project</string><string>$REPO</string>
    <string>python</string><string>$REPO/scripts/post_match.py</string>
  </array>
  <key>WorkingDirectory</key><string>$REPO</string>
  <key>StartInterval</key><integer>3600</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$REPO/data/logs/launchd_postmatch.out</string>
  <key>StandardErrorPath</key><string>$REPO/data/logs/launchd_postmatch.err</string>
</dict></plist>
PL
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Installed $LABEL (hourly). Logs: $REPO/data/logs/"
# The post-match job already runs auto_parse; remove the old agent so it isn't run twice.
OLD=com.dotawise.autoparse
launchctl bootout "gui/$(id -u)/$OLD" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/$OLD.plist"
echo "Removed $OLD (now part of $LABEL)."
