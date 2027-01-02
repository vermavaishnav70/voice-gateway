#!/usr/bin/env bash
# Set up or update voice-gateway on a secondary macOS host over SSH.
# Usage (run on the secondary Mac, or pipe via `ssh user@host 'bash -s' < scripts/deploy_mac.sh`):
#   REPO_DIR="$HOME/voice-gateway" BRANCH="main" ./scripts/deploy_mac.sh

set -euo pipefail

# Non-interactive SSH shells on macOS omit Homebrew and ~/.local/bin from PATH.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

REPO_URL="${REPO_URL:-https://github.com/vermavaishnav70/voice-gateway.git}"
REPO_DIR="${REPO_DIR:-$HOME/voice-gateway}"
BRANCH="${BRANCH:-main}"
HOST="${GATEWAY_HOST:-127.0.0.1}"
PORT="${GATEWAY_PORT:-7860}"
LABEL="com.voice-gateway.server"
PLIST_PATH="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG_DIR="$REPO_DIR/logs"

echo "==> Checking prerequisites"
if ! command -v git >/dev/null 2>&1; then
  echo "Error: git not found. Run: xcode-select --install" >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi
UV_BIN="$(command -v uv)"

if [ ! -d "$REPO_DIR/.git" ]; then
  if [ -d "$REPO_DIR" ] && [ -n "$(ls -A "$REPO_DIR" 2>/dev/null)" ]; then
    echo "==> Initializing $REPO_DIR from $REPO_URL (preserving existing files like .env)"
    git -C "$REPO_DIR" init -b "$BRANCH"
    git -C "$REPO_DIR" remote add origin "$REPO_URL"
    git -C "$REPO_DIR" fetch origin "$BRANCH"
    git -C "$REPO_DIR" checkout -f -B "$BRANCH" "origin/$BRANCH"
  else
    echo "==> Cloning $REPO_URL into $REPO_DIR"
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"
  fi
else
  echo "==> Updating $REPO_DIR ($BRANCH)"
  git -C "$REPO_DIR" fetch origin "$BRANCH"
  git -C "$REPO_DIR" checkout "$BRANCH"
  git -C "$REPO_DIR" pull --ff-only origin "$BRANCH"
fi

cd "$REPO_DIR"

if [ ! -f "$REPO_DIR/.env" ]; then
  echo "Error: $REPO_DIR/.env is missing." >&2
  echo "Copy it from your main Mac first, e.g.:" >&2
  echo "  scp .env <user>@<secondary-mac>:$REPO_DIR/.env" >&2
  exit 1
fi

echo "==> Syncing Python dependencies"
"$UV_BIN" sync --frozen --no-dev

mkdir -p "$LOG_DIR" "$HOME/Library/LaunchAgents"

echo "==> Writing launchd service: $PLIST_PATH"
cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$LABEL</string>
  <key>WorkingDirectory</key>
  <string>$REPO_DIR</string>
  <key>ProgramArguments</key>
  <array>
    <string>$REPO_DIR/.venv/bin/python</string>
    <string>scripts/run_gateway.py</string>
    <string>--host</string>
    <string>$HOST</string>
    <string>--port</string>
    <string>$PORT</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>$LOG_DIR/gateway.out.log</string>
  <key>StandardErrorPath</key>
  <string>$LOG_DIR/gateway.err.log</string>
</dict>
</plist>
EOF

echo "==> Restarting $LABEL"
launchctl enable "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
sleep 1
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
launchctl kickstart -k "gui/$(id -u)/$LABEL"

echo "==> Waiting for health check on http://$HOST:$PORT/api/health"
for _ in $(seq 1 30); do
  if curl -fsS "http://$HOST:$PORT/api/health" >/dev/null 2>&1; then
    echo "OK: voice-gateway is running at http://$HOST:$PORT"
    echo "Logs: tail -f $LOG_DIR/gateway.err.log"
    exit 0
  fi
  sleep 1
done

echo "Warning: health check did not pass within 30s. Check logs:" >&2
echo "  tail -n 50 $LOG_DIR/gateway.err.log" >&2
exit 1
