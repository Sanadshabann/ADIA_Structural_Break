#!/bin/bash
# Kill a job if Windows free commit drops below 1.5GB (WSL VM teardown protection).
# Usage: scripts/guard_commit.sh <pgrep-pattern> <logfile>
# The pattern should use a [x] bracket trick so it cannot match this script's own cmdline.
cd /home/sanadshaban/local_dev/ADIA_Structural_Break
PAT="$1"; LOG="$2"
sleep 5
while pgrep -f "$PAT" >/dev/null; do
  f=$(timeout 20 powershell.exe -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB,1)" 2>/dev/null | tr -d '\r')
  echo "$(date +%T) free_commit=${f}G ($PAT)" >> logs_host_mem.log
  if awk -v f="$f" 'BEGIN{exit !(f!="" && f+0<1.5)}'; then
    pkill -f "$PAT"; echo "$(date +%T) GUARD KILLED '$PAT' at ${f}G" | tee -a "$LOG"
  fi
  sleep 15
done
