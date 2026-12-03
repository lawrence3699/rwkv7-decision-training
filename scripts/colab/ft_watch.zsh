#!/bin/zsh
# Wait for the next line that matters in the supervisor's log (scripts/colab/ft_supervisor.zsh), then print the new
# lines and "NEXT <line number>" (the argument of the next call). Exits 3 when the supervisor is not running.
#   zsh scripts/colab/ft_watch.zsh <from line> ['regex']
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
L=logs/colab/ft_sup.log; from=${1:-0}; pat=${2:-'^[0-9-]+ [0-9:]+ (ALERT|DONE|PAUSED|ROLLOVER|LOST|MARK|RUNNING)'}; seen=$from      # the keyword right after the time stamp
while true; do
  n=$(wc -l < $L 2>/dev/null | tr -d ' '); n=${n:-0}
  if [ $n -gt $seen ]; then
    if sed -n "$((seen + 1)),${n}p" $L | grep -Eq "$pat"; then
      sed -n "$((from + 1)),${n}p" $L | tail -n 40; echo "NEXT $n"; exit 0
    fi
    seen=$n
  fi
  if ! pgrep -f "ft_supervisor.zsh" > /dev/null; then
    echo "SUPERVISOR NOT RUNNING"; sed -n "$((from + 1)),\$p" $L | tail -n 12; echo "NEXT $n"; exit 3
  fi
  sleep 30
done
