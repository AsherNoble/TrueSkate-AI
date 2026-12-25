#!/bin/bash
# One-time rig setup, run once from the rig's Terminal:
#   sudo bash install_xr2_wifi_tunnel_sudo.sh
# Lets the rig user start the bounded XR2 Wi-Fi tunnel (ios_wifi_tunnel.py, 30-minute
# cap, never pairs) without a password. Root owns the wrapper and the tunnel script, and
# the sudo rule names only that wrapper, which accepts nothing but an optional IPv4 address. The wrapper runs the rig
# user's Python 3.13 environment as root, so the rule is only as strong as that account.
# Remove with: sudo rm /etc/sudoers.d/trueskate-xr2-wifi-tunnel; sudo rm -r /usr/local/libexec/trueskate
set -eu
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
RIG_USER=training-server
HOME_DIR=/Users/$RIG_USER
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=/usr/local/libexec/trueskate
PYTHON=$HOME_DIR/trueskate-ai-runtime/tmp/pmd3-xr2-20261007/venv313/bin/python
UDID=$(grep '^IPHONE_XR2_UDID' "$HOME_DIR/trueskate-ai/.env" | cut -d= -f2 | tr -d '"\r ')
[ -n "$UDID" ] && [ -x "$PYTHON" ] && [ -f "$HERE/ios_wifi_tunnel.py" ] || { echo "missing UDID, Python 3.13 or tunnel script"; exit 1; }
mkdir -p "$DEST"
install -o root -g wheel -m 0644 "$HERE/ios_wifi_tunnel.py" "$DEST/ios_wifi_tunnel.py"
printf '%s\n' "$UDID" > "$DEST/xr2.udid"
cat > "$DEST/xr2-wifi-tunnel" <<WRAP
#!/bin/sh
# Optional single argument: XR2's IPv4 address, for networks where its name does not resolve.
HOST=Test-XR-2.local
if [ "\$#" -gt 1 ]; then echo "at most one IPv4 address" >&2; exit 2; fi
if [ "\$#" = 1 ]; then
  case "\$1" in *[!0-9.]*|"") echo "IPv4 address only" >&2; exit 2;; esac
  HOST=\$1
fi
exec "$PYTHON" "$DEST/ios_wifi_tunnel.py" --udid "\$(cat $DEST/xr2.udid)" \\
  --host "\$HOST" --pair-dir "$HOME_DIR/.pymobiledevice3" --lifetime 1800
WRAP
chown root:wheel "$DEST" "$DEST/xr2.udid" "$DEST/xr2-wifi-tunnel"
chmod 0755 "$DEST" "$DEST/xr2-wifi-tunnel"; chmod 0644 "$DEST/xr2.udid"
RULE=/etc/sudoers.d/trueskate-xr2-wifi-tunnel
printf '%s ALL=(root) NOPASSWD: %s\n' "$RIG_USER" "$DEST/xr2-wifi-tunnel" > "$RULE.new"
chmod 0440 "$RULE.new"
visudo -cf "$RULE.new" && mv "$RULE.new" "$RULE"
echo "installed: sudo -n $DEST/xr2-wifi-tunnel"
