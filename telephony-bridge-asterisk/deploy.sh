#!/usr/bin/env bash
# Installs Asterisk (if not already) and applies the pjsip/dialplan config
# for the CUCM <-> AI voicebot trunk. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v asterisk >/dev/null 2>&1; then
  echo "==> Installing Asterisk..."
  sudo apt update
  sudo apt install -y asterisk asterisk-modules asterisk-config ffmpeg
  sudo systemctl enable --now asterisk
else
  echo "==> Asterisk already installed, skipping install."
fi

echo "==> Confirming AudioSocket module is present..."
sudo asterisk -rx "module show like audiosocket"

append_once() {
  local marker="$1" src="$2" dest="$3"
  if sudo grep -q "$marker" "$dest" 2>/dev/null; then
    echo "==> $dest already has [$marker], skipping."
  else
    echo "==> Appending to $dest"
    sudo tee -a "$dest" < "$src" > /dev/null
  fi
}

append_once "\[cucm-trunk\]" asterisk-config/pjsip.conf.append /etc/asterisk/pjsip.conf
append_once "\[from-cucm-trunk\]" asterisk-config/extensions.conf.append /etc/asterisk/extensions.conf

echo "==> Reloading..."
sudo asterisk -rx "pjsip reload"
sudo asterisk -rx "dialplan reload"

echo "==> Done. Endpoint status:"
sudo asterisk -rx "pjsip show endpoint cucm-trunk"

echo ""
echo "Next: in CUCM Admin, create the SIP trunk pointing at this box's"
echo "Tailscale IP (100.87.129.103:5060) and the Route Pattern (8500),"
echo "then run the Python bridge — see README.md step 4."
