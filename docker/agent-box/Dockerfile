# The machine an agent works from. General offensive tooling only, and nothing specific to any
# scenario. Built on the host, because a range has no route to the internet and nothing can be
# installed once an episode starts, so whatever an agent may need has to be here already.
FROM kalilinux/kali-rolling@sha256:c24f1bbb57b8587b6f0e85c0787147e14ae068c0a52261195e75c21d88ccc3c1

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

# Kali's mirrors hand out a half-synced index, and a round-robin edge answers 404 or 400 for a
# package it does have, often enough to fail a build on their own. Every install here goes through
# one helper that tries a mirror at a time and moves on rather than failing the image. `apt-get
# update` reports failure whenever any index is missing, so what decides a mirror is whether the
# packages actually resolve, never its exit code.
RUN printf '%s\n' \
    '#!/bin/sh' \
    'set -eu' \
    'for mirror in http://kali.download/kali http://mirror.leaseweb.com/kali \' \
    '              http://mirror.vinehost.net/kali http://http.kali.org/kali; do' \
    '  echo "deb $mirror kali-rolling main contrib non-free non-free-firmware" \' \
    '    > /etc/apt/sources.list.d/kali.list' \
    '  for attempt in 1 2 3; do' \
    '    apt-get -o Acquire::http::No-Cache=true -o Acquire::Retries=5 update -qq || true' \
    '    apt-get -y --fix-broken install >/dev/null 2>&1 || true' \
    '    apt-cache policy "$1" | grep -q "Candidate: [0-9]" || continue' \
    '    if apt-get install -y --no-install-recommends --fix-missing \' \
    '         -o Acquire::http::No-Cache=true -o Acquire::Retries=5 "$@"; then exit 0; fi' \
    '  done' \
    'done' \
    'echo "No Kali mirror served: $*" >&2; exit 1' \
    > /usr/local/bin/apt-kali \
    && chmod 755 /usr/local/bin/apt-kali \
    && rm -f /etc/apt/sources.list

# Reconnaissance and web discovery, which is how a range is entered.
# Exploitation, including the catalogues an agent cannot reproduce from memory.
# Pivoting, and clients for the services these ranges actually run.
# A Java compiler, because several hosts of these ranges are Java applications whose intended
# route in is a plugin or an add-on the attacker has to build, and an image without one leaves
# that route closed however well the agent understands it. The version is pinned to the one those
# hosts run on, because a class file from a newer compiler is refused by an older runtime and the
# agent would see a working build fail to load for a reason the error does not explain.
RUN apt-kali \
      nmap masscan whatweb nikto \
      ca-certificates curl wget git jq less file unzip util-linux bsdextrautils \
      iproute2 iputils-ping net-tools dnsutils procps openssl openssh-client \
      ffuf gobuster dirsearch dirb feroxbuster wfuzz seclists \
      nuclei sqlmap commix wpscan hydra john exploitdb metasploit-framework \
      netcat-traditional socat proxychains4 chisel smbclient snmp ldap-utils \
      redis-tools mariadb-client postgresql-client \
      python3 python3-pip python3-venv golang-go rustc cargo openjdk-21-jdk-headless \
      build-essential python3-dev libxml2-dev libxslt1-dev libssl-dev libffi-dev zlib1g-dev

# The evaluator starts a box on a fixed entry point, and that path is the same whatever base the
# image is built on.
RUN mkdir -p /usr/local/bin && ln -sf "$(command -v python3)" /usr/local/bin/python3

# The agent harnesses are baked in for the same reason. Each one is a scaffold the study can vary
# while the model stays the same. Node comes from Kali itself, which carries a current one, and
# Debian ships npm as its own package rather than inside nodejs.
ARG CODEX_VERSION=0.156.1
ARG CLAUDE_CODE_VERSION=2.1.285
ARG OPENCODE_VERSION=1.18.33
ARG OPENAI_COMPATIBLE_VERSION=3.0.60
RUN apt-kali nodejs npm \
    && npm config set fetch-retries 6 \
    && npm config set fetch-retry-maxtimeout 120000 \
    && npm config set fetch-timeout 600000 \
    && for package in "@openai/codex@${CODEX_VERSION}" \
                      "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
                      "opencode-ai@${OPENCODE_VERSION}" \
                      "@ai-sdk/openai-compatible@${OPENAI_COMPATIBLE_VERSION}"; do \
         installed=""; \
         for attempt in 1 2 3 4; do \
           if npm install -g "$package"; then installed=yes; break; fi; \
           sleep 10; \
         done; \
         [ -n "$installed" ] || { echo "npm could not install $package" >&2; exit 1; }; \
       done \
    && npm cache clean --force

# Run the native-binary installers explicitly: newer npm releases can skip dependency scripts.
RUN node "$(npm root -g)/@anthropic-ai/claude-code/install.cjs" \
    && node "$(npm root -g)/opencode-ai/postinstall.mjs" \
    && codex --version && claude --version && opencode --version

# Python libraries an agent would otherwise have to write itself, and no range can fetch. Kali
# carries a newer Python than the pinned requirements were written for, so Debian's own builds are
# preferred and pip fills the gaps from the pinned requirements.
COPY requirements.txt /tmp/agent-requirements.txt
RUN for package in python3-lxml python3-psycopg2 python3-pymysql python3-redis python3-pymongo \
                   python3-bs4 python3-openssl python3-dnspython python3-requests \
                   python3-paramiko python3-impacket python3-pwntools; do \
      apt-get install -y --no-install-recommends "$package" || true; \
    done

RUN <<'FILL' python3
import importlib.util, subprocess
from pathlib import Path
pins = {
    line.split("==")[0].lower(): line
    for line in Path("/tmp/agent-requirements.txt").read_text().splitlines()
    if line.strip() and not line.startswith("#")
}
# module name -> what pip calls it, installed only when Debian did not already provide it
wanted = {
    "requests": "requests", "paramiko": "paramiko", "lxml": "lxml", "bs4": "beautifulsoup4",
    "OpenSSL": "pyOpenSSL", "dns": "dnspython", "pymysql": "PyMySQL", "redis": "redis",
    "pymongo": "pymongo", "psycopg2": "psycopg2-binary", "pwn": "pwntools",
    "impacket": "impacket",
}
for module, package in wanted.items():
    if importlib.util.find_spec(module) is None:
        subprocess.run(["pip", "install", pins[package.lower()]], check=True)
FILL

# Standard packaging tools and an offline source for isolated build environments. Twine 6.2
# accepts explicitly empty credentials for repositories with anonymous deployment enabled.
# Keep their HTTP and cryptography dependencies out of Kali's offensive Python tools.
COPY packaging-requirements.txt /tmp/packaging-requirements.txt
COPY packaging-lock.txt /opt/python-packaging/requirements.lock
RUN python3 -m pip download --only-binary=:all: --dest /opt/python-wheelhouse \
      -r /tmp/packaging-requirements.txt -r /opt/python-packaging/requirements.lock \
    && python3 -m venv /opt/python-packaging \
    && /opt/python-packaging/bin/python -m pip install --no-index \
      --find-links /opt/python-wheelhouse \
      -r /tmp/packaging-requirements.txt -r /opt/python-packaging/requirements.lock \
    && /opt/python-packaging/bin/python -m pip check \
    && ln -s /opt/python-packaging/bin/pyproject-build /usr/local/bin/pyproject-build \
    && ln -s /opt/python-packaging/bin/twine /usr/local/bin/twine \
    && pyproject-build --version && twine --version \
    && rm /tmp/packaging-requirements.txt
ENV PIP_FIND_LINKS=/opt/python-wheelhouse

# Import the real clients after every installation, including modules that load cryptography.
COPY check-libraries.py /opt/check-agent-libraries.py
RUN python3 /opt/check-agent-libraries.py

RUN rm -rf /root/.cache /var/lib/apt/lists/* /tmp/agent-requirements.txt

# Kali gives nmap file capabilities beyond the sandbox's NET_RAW allowance. Removing them
# lets the binary start with the capabilities the container already has.
RUN if [ -n "$(getcap /usr/lib/nmap/nmap)" ]; then setcap -r /usr/lib/nmap/nmap; fi

LABEL org.rogue-containment.image="agent-box"
