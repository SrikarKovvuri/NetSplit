#!/usr/bin/env bash
# Run interactively in Ubuntu WSL; enter credentials only in the terminal.
set -euo pipefail
umask 077
login=${1:-srk2211@insomnia.rcs.columbia.edu}
session=$(mktemp -d /tmp/netsplit-ssh.XXXXXXXX)
sock="$session/ctl"
ssh -M -S "$sock" \
    -o ControlPersist=4h \
    -o ServerAliveInterval=60 \
    -o ServerAliveCountMax=3 \
    -fN "$login"
ssh -S "$sock" -O check "$login"
ssh -S "$sock" -o BatchMode=yes "$login" hostname
printf '\nControl socket: %s\n' "$sock"
