#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# The whole OpenGL and OpenCL test on the tablet: as root, with the screen on and somebody logged in at the desktop.
# usage: run.sh [user of the desktop, default macos]
# Software first, then (with a kernel that knows `gpu gl`) on the GPU: offscreen, then windows, then the benchmarks. Only the program
# "glcheck" gets OpenGL on the GPU, and only while this runs. Nothing is installed. Results: this folder, *.txt; the table is at the end.
cd "$(dirname "$0")" || exit 1
U=${1:-macos}; ID=$(id -u "$U") || exit 1; bad=""
[ "$(id -u)" = 0 ] || { echo "run it as root"; exit 1; }
chown -R "$U" . ; rm -f ./*.txt
desk() { launchctl asuser "$ID" sudo -H -u "$U" "$@"; }
say() { echo "$*" | tee -a all.txt; }
ask() { # a console command, and its answer: the last line of the kernel's log with that mark
  sysctl -w kern.opd2515.cmd="$1" >/dev/null 2>&1; sleep 0.6; sysctl -n kern.opd2515.klog 2>/dev/null | grep -a "$2" | tail -1; }
faults() { ask "gpu" '\[gpu\] faults:' | grep -oE 'unbound buffers=[0-9]+|refused there=[0-9]+|real=[0-9]+' | tr '\n' ' '; ask "gpu hang" '\[gpu\] hang: limit=' | grep -oE 'seen=[0-9]+ jobs lost=[0-9]+'; }
crashes() { ls /Library/Logs/DiagnosticReports "/Users/$U/Library/Logs/DiagnosticReports" 2>/dev/null | grep -icE "$1"; }

if [ ! -x ./glcheck ]; then sudo -H -u "$U" bash ./build.sh 2>&1 | tee build.txt; fi
[ -x ./glcheck ] || { say "GL TEST: NOT BUILT, see $PWD/build.txt"; exit 1; }
ws=$(pgrep -x WindowServer); f0=$(faults); c0=$(crashes 'windowserver|panic')

say "== software"
desk ./glcheck --software gl > soft.txt 2>&1; head -2 soft.txt | tee -a all.txt; tail -1 soft.txt | tee -a all.txt
state=$(ask "gpu gl" '\[gpu\] gl:')
if [ -n "$state" ]; then
  trap 'sysctl -w kern.opd2515.cmd="gpu gl boot" >/dev/null 2>&1' EXIT
  ask "gpu gl glcheck" '\[gpu\] gl:' >/dev/null
else
  say "this kernel has no \"gpu gl\": without agx-glbundle=1 on its start line everything below is software again"
fi
say "== GPU, offscreen";  desk ./glcheck gl cl- > gpu.txt 2>&1;       head -2 gpu.txt | tee -a all.txt; tail -1 gpu.txt | tee -a all.txt
f1=$(faults); [ "$f1" = "$f0" ] || bad="$bad, GPU faults offscreen"
if grep -q "runs on the GPU" gpu.txt; then
  say "== GPU, windows";  desk ./glcheck win- > win.txt 2>&1;         grep -E '^(PASS|FAIL|CRASH|HANG|SKIP)' win.txt | tee -a all.txt
  f2=$(faults); [ "$f2" = "$f1" ] || bad="$bad, GPU faults with windows"
  ask "gpu gl" '\[gpu\] gl:' | tee -a all.txt
else
  bad="$bad, OpenGL is in software"; : > win.txt; f2=$f1
fi
say "== speed";           desk ./glcheck --bench > bench.txt 2>&1;    grep -A20 '^benchmark' bench.txt | tee -a all.txt

say ""; say "== everything that is not PASS on the GPU, and what the software renderer said to it"
grep -hE '^(FAIL|CRASH|HANG|SKIP)' gpu.txt win.txt | while read -r r n rest; do
  s=$(awk -v n="$n" '$2 == n { print $1 }' soft.txt); printf '%-6s %-18s software: %-5s %s\n' "$r" "$n" "${s:--}" "$(echo "$rest" | cut -c1-230)"; done | tee -a all.txt
count() { cat gpu.txt win.txt | grep -c "^$1 "; }
say ""; say "GPU before: $f0"; say "GPU after:  $(faults)"
[ "$(pgrep -x WindowServer)" = "$ws" ] || bad="$bad, WindowServer started again"
[ "$(crashes 'windowserver|panic')" = "$c0" ] || bad="$bad, a new report of WindowServer or a panic"
[ "$(count FAIL)$(count CRASH)$(count HANG)" = 000 ] || bad="$bad, cases failed"
say "| software $(tail -1 soft.txt | cut -d'|' -f2) | GPU $(count PASS) PASS, $(count FAIL) FAIL, $(count CRASH) CRASH, $(count HANG) HANG, $(count SKIP) SKIP |"
[ -z "$bad" ] && say "GL TEST: ALL GOOD" || say "GL TEST: NOT GOOD: ${bad#, } (all of it: $PWD/all.txt)"
[ -z "$bad" ]
