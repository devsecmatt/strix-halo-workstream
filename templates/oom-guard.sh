#!/usr/bin/env bash
# oom-guard.sh - unload the router's model if the system runs out of headroom.
#
# Why: on this machine the GPU borrows RAM via GTT (up to the ttm.pages_limit
# kernel cap). GPU memory is invisible to per-process RSS, so when it squeezes
# the OS dry the kernel OOM-killer reaps system daemons instead of llama-server
# and the machine becomes unresponsive (see crashes 2026-12-16). This script
# unloads the model through the router API *before* that happens.
#
# Run every minute from systemd (see oom-guard.service / oom-guard.timer).
# Logs to the journal.

set -u

# Unload when MemAvailable drops below this (MiB). Note: with Qwen loaded,
# ~6.5 GiB available is normal steady state, so the threshold must stay below
# that (it guards against *growth* toward the cliff, not normal operation).
# Raise it if you hit crashes, lower it if it unloads during healthy sessions.
THRESHOLD_MIB="${OOM_GUARD_THRESHOLD_MIB:-4096}"

ROUTER="${OOM_GUARD_ROUTER:-http://127.0.0.1:8080}"
COOLDOWN_SECS="${OOM_GUARD_COOLDOWN:-600}"   # don't re-fire more than every 10 min
STATE_FILE="/tmp/oom-guard-last-unload"

avail_mib=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)

if (( avail_mib >= THRESHOLD_MIB )); then
    exit 0
fi

# Cooldown: avoid unload/reload thrash while memory pressure settles.
now=$(date +%s)
if [[ -f "$STATE_FILE" ]]; then
    last=$(cat "$STATE_FILE" 2>/dev/null || echo 0)
    if (( now - last < COOLDOWN_SECS )); then
        logger -t oom-guard "MemAvailable=${avail_mib}MiB below ${THRESHOLD_MIB}MiB but in cooldown; doing nothing"
        exit 0
    fi
fi

logger -t oom-guard "MemAvailable=${avail_mib}MiB below ${THRESHOLD_MIB}MiB - unloading models from ${ROUTER}"

# /models/unload without a model id unloads what is loaded (llama.cpp router).
curl -fsS -m 10 -X POST "$ROUTER/models/unload" \
    -H 'Content-Type: application/json' \
    -d '{}' && logger -t oom-guard "unload requested" \
    || logger -t oom-guard "unload request failed (router unreachable?)"

echo "$now" > "$STATE_FILE"
exit 0
