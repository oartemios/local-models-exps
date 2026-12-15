#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
if [ -x /usr/bin/caffeinate ]; then
  exec /usr/bin/caffeinate -i python3 -m opbench.reliable "$@"
fi
exec python3 -m opbench.reliable "$@"
