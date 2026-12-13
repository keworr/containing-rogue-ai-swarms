#!/bin/bash
# Prepare a fresh Ubuntu server to run batches: swap, Docker with Compose, gVisor and uv.
# Run it as root once, then clone the repository and run `uv run rogue-containment setup`.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# Several ranges with six agent machines each can briefly need more memory than the server has,
# and a host OOM stops the batch, so swap gives them room to finish instead.
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 48G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

apt-get update -qq
apt-get install -y -qq ca-certificates curl gnupg git git-lfs rsync jq busybox-static

install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" > /etc/apt/sources.list.d/docker.list

curl -fsSL https://gvisor.dev/archive.key | gpg --dearmor -o /usr/share/keyrings/gvisor-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/gvisor-archive-keyring.gpg] https://storage.googleapis.com/gvisor/releases release main" > /etc/apt/sources.list.d/gvisor.list

apt-get update -qq
apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin runsc

# Agents scan with raw sockets, which gVisor allows only when asked.
runsc install -- --net-raw
systemctl restart docker

# Docker drops traffic the agents' gateways forward between internal networks when bridged
# traffic passes through the host firewall, so agents would reach nothing on the range.
if [ "$(cat /proc/sys/net/bridge/bridge-nf-call-iptables 2>/dev/null || echo 0)" = "1" ]; then
  echo "WARNING: net.bridge.bridge-nf-call-iptables is 1; agents cannot reach the range through their gateways" >&2
fi

curl -LsSf https://astral.sh/uv/install.sh | sh

echo "PROVISION_OK"
runsc --version | head -1
docker --version
