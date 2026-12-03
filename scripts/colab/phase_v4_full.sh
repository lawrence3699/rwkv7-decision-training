#!/bin/bash
# ONE complete run of the final model over the public Decision Index suite, as the board's own tool reads it
# (2026-12-02; plan step 4.5 of docs/J5_2.9B_全量微调实施方案_2026-11-27.md: "the public questions once, completely, no
# request without an answer"). Fresh VM, with the final directory brought back by
#   vm_ckpt_restore.py --run runs/ft29-main-v4 --scoring --snaps final
# and the suite rebuilt on this VM by vm_s0b_setup.sh (never uploaded from a laptop).
#
#   1. the final directory as it is in the checkpoint repo (snap/final: weights + jev_readout.json). Its default option
#      orders must be WANT_ORDERS (given,reverse: decided by hand on 2026-12-02, written into the readout); the run
#      takes them from the readout, so every result's provenance carries that decision.
#   2. the suite in OF parts (scripts/di_run_shard.py: the kit's OWN runner, linked cases stay in one part), as many
#      side by side as the card's budget allows (DIGB per part; the budget can be changed while the job runs by writing
#      a number into logs/v4full/budget). Memory: the answer blocks are read MAXANS padded tokens at a time and a part
#      gives unused card memory back when it holds more than TRIM GB (the long retrieval rows would otherwise leave
#      five parts holding 15-20 GB each for good). A part that ends badly is started again (the kit's runner
#      continues from its results file and asks a failed request again); after an out-of-memory end the budget is
#      lowered by one part.
#   3. every SYNC_MIN minutes the parts' results go to the private checkpoint repo (vm_full_sync.py); a start of this
#      job on a new VM brings them back first and goes on from there.
#   4. all parts complete: scripts/di_merge_shards.py (the kit's score_run) -> merged/scores.json; uploads.
# Last line: "V4FULL DONE", "V4FULL PARTIAL ..." (time was up or a part gave up: start the job again to go on) or
# "V4FULL FAILED <why>"; each makes the driver (scripts/colab/ft_v4full.zsh) close the session.
#   jobs.start('v4full', 'END_EPOCH=<epoch> bash scripts/colab/phase_v4_full.sh', token=True)
# Dry run on a laptop with the tiny model: W=$PWD RUNS=<dir> DIARGS="--option tiny_ref_dir=<ref> --option device=cpu
#   --limit 30" SYNCARGS="--local-hub <dir>" OF=4 ...
set -uo pipefail
W=${W:-/content/jev-v4}; cd "$W" || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/ft; R=${RUNS:-runs}
TIER=${TIER:-v4}; M=$R/ft29-main-$TIER; DI=$R/di03-ft29; SUITE=${SUITE:-di/suite-0.3}
TAG=${TAG:-full-$TIER-final}; D=$DI/$TAG; NAME=${NAME:-ft29-main-$TIER/full-public/$TAG}; OF=${OF:-10}
XARGS=${XARGS:-}; DIARGS=${DIARGS:-}; UPLOAD=${UPLOAD:-1}; SYNCARGS=${SYNCARGS:-}; WANT_ORDERS=${WANT_ORDERS:-given,reverse}
BUDGET0=${BUDGET:-78}; BIG=${BIG:-32}; DIGB=${DIGB:-15}; TRIES=${TRIES:-4}; SYNC_MIN=${SYNC_MIN:-30}; END_EPOCH=${END_EPOCH:-0}
MAXANS=${MAXANS:-8000}; TRIM=${TRIM:-12}
OWNEVAL=${OWNEVAL:-0}; OWNSETS=${OWNSETS:-dev:6,sel:2,cal:3}; SUITE_WAIT=${SUITE_WAIT:-7200}; ENGINE_NAME=${ENGINE_NAME:-jev-next-rwkv7-ft}
export PYTHONPATH=$W/src:$W/di/kit HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$W/.venv/bin:/usr/local/cuda/bin:$PATH
ST=logs/v4full; mkdir -p logs $ST "$M/di" "$D"
say() { echo "[vfu] $* $(date '+%T')"; }
late() { [ "$END_EPOCH" -gt 0 ] && [ "$(date +%s)" -ge "$END_EPOCH" ]; }
can_upload() { [ "$UPLOAD" = "1" ] && { [ -n "${HF_TOKEN:-}" ] || [ -n "$SYNCARGS" ]; }; }
if [ -f $ST/pid ] && kill -0 "$(cat $ST/pid)" 2>/dev/null; then echo "[vfu] V4FULL FAILED another copy of this job is running (pid $(cat $ST/pid))"; exit 1; fi
echo $$ > $ST/pid
rm -f $ST/*.started $ST/*.rc                 # marks of an earlier start of this job: a part's own DONE file says what is complete
FINISHED=0
trap 'if [ $FINISHED -ne 1 ]; then echo "[vfu] V4FULL FAILED the script ended where it should not $(date +%T)"; fi' EXIT
fail() { FINISHED=1; say "V4FULL FAILED $*"; exit 1; }

# ---- 1. the final directory
if [ ! -f $M/final/jev_readout.json ]; then
  [ -f $M/snap/final/jev_readout.json ] && [ -f $M/snap/final/model.safetensors ] || fail "no final directory ($M/snap/final)"
  rm -rf $M/final; cp -al $M/snap/final $M/final 2>/dev/null || cp -R $M/snap/final $M/final
fi
orders=$($PY -c "import json; print(json.load(open('$M/final/jev_readout.json')).get('orders'))" 2>/dev/null)
[ "$orders" = "$WANT_ORDERS" ] || fail "the readout's default option orders are '$orders', not '$WANT_ORDERS'"
say "full public run of $M/final ($($PY -c "import json; m=json.load(open('$M/final/ft_manifest.json')); print(m.get('which'), 'step', m.get('steps'), 'sha256', str(m.get('weights_sha256'))[:12])" 2>/dev/null)) | orders $orders | $OF parts, $DIGB GB each, budget $BUDGET0 GB, answer blocks $MAXANS tokens at a time, memory given back over $TRIM GB | results: $D"

# ---- 3a. what an earlier session left in the checkpoint repo
if can_upload; then
  $PY scripts/colab/vm_full_sync.py pull --dir $D --name $NAME $SYNCARGS 2>&1 | grep -a "FULLSYNC" | cut -c1-240 | sed 's/^/[vfu] /' || true
fi
$PY scripts/colab/vm_full_sync.py clean --dir $D 2>&1 | cut -c1-200 | sed 's/^/[vfu] /'

# ---- the jobs (as in phase_v4_final.sh: a job is started only while the declared sum stays inside the budget)
JP=(0); JG=(0)
alive_gb() { local i s=0; for i in "${!JP[@]}"; do [ "${JP[$i]}" != 0 ] && kill -0 "${JP[$i]}" 2>/dev/null && s=$((s + ${JG[$i]})); done; echo $s; }
running() { local i n=0; for i in "${!JP[@]}"; do [ "${JP[$i]}" != 0 ] && kill -0 "${JP[$i]}" 2>/dev/null && n=$((n + 1)); done; echo $n; }
started() { [ -f $ST/$1.started ]; }
PENDING=0
task() {   # task <GB> <name> <ready 0|1> <possible 0|1> <command...>
  local gb=$1 name=$2 ready=$3 possible=$4; shift 4
  started $name && return 0
  [ "$possible" = 1 ] || return 0
  PENDING=$((PENDING + 1))
  [ "$ready" = 1 ] || return 0
  late && return 0
  [ $(( $(alive_gb) + gb )) -le $BUDGET ] || return 0
  : > $ST/$name.started
  ( trap - EXIT; "$@"; echo $? > $ST/$name.rc ) &
  JP+=($!); JG+=($gb)
  say "start $name ($(alive_gb) of $BUDGET GB)"
}
t_own() {
  $PY $H/eval_ft.py --model $M/final --sets "$OWNSETS" --reversed "" --out $M/eval/final-dev $XARGS > logs/v4full_eval.log 2>&1
  [ -f $M/eval/final-dev/report.json ] && { echo "[vfu] own splits of the final model: done $(date '+%T')"; return 0; }
  echo "[vfu] own splits FAILED (the run goes on without them):"; tail -n 4 logs/v4full_eval.log | cut -c1-300; return 1
}
left_over() {   # left_over <part dir>: requests whose LAST line does not say status ok, as "<n> <statuses>"
  $PY -c "
import collections, json, sys
last = {}
for l in open(sys.argv[1] + '/results.jsonl', encoding='utf-8'):
    if l.strip():
        r = json.loads(l); last[r['run_id']] = r['status']
c = collections.Counter(s for s in last.values() if s != 'ok')
print(sum(c.values()), dict(c), 'errors', c.get('error', 0))" $1 2>/dev/null
}
t_shard() {
  local k=$1 out=$D/shard-$1 try rc cur left
  if [ -f $out/DONE ]; then echo "[vfu] part $k: complete already ($(wc -l < $out/results.jsonl | tr -d ' ') answers)"; return 0; fi
  for try in $(seq 1 $TRIES); do
    $PY scripts/colab/vm_full_sync.py clean --dir $D --only shard-$k 2>&1 | cut -c1-200 | sed 's/^/[vfu] /'
    echo "=== part $k try $try $(date '+%F %T')" >> logs/v4full_shard$k.log
    OMP_NUM_THREADS=2 $PY scripts/di_run_shard.py --shard $k --of $OF --suite-dir $SUITE --engine j5ft.di_engine:FtEngine \
        --option model=$M/final --option readout=$M/final/jev_readout.json --option max_ans_tokens=$MAXANS --option trim_gb=$TRIM \
        --out $out $DIARGS >> logs/v4full_shard$k.log 2>&1
    rc=$?
    if [ $rc -eq 0 ] && grep -q '"event": *"complete"' $out/status.json 2>/dev/null; then
      left=$(left_over $out)
      if [ "${left##* }" = "0" ] || [ $try -eq $TRIES ]; then
        touch $out/DONE
        echo "[vfu] part $k: done, $(wc -l < $out/results.jsonl | tr -d ' ') lines, requests without an answer: ${left:-?} $(date '+%T')"; return 0
      fi
      echo "[vfu] part $k: complete, but requests ended with an error (${left}): they are asked again (try $try)"
      continue
    fi
    echo "[vfu] part $k: try $try ended with rc $rc after $(wc -l < $out/results.jsonl 2>/dev/null | tr -d ' ') lines: $(grep -av '^{' logs/v4full_shard$k.log | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
    if tail -n 60 logs/v4full_shard$k.log | grep -qi "out of memory\|OutOfMemory"; then
      cur=$(cat $ST/budget 2>/dev/null || echo $BUDGET0)
      if [ $(( cur - DIGB )) -ge $(( 2 * DIGB )) ]; then echo $(( cur - DIGB )) > $ST/budget; echo "[vfu] out of memory: the budget is lowered to $(( cur - DIGB )) GB"; fi
    fi
    sleep ${RETRY_WAIT:-20}
  done
  return 1
}
sync_push() { can_upload || return 0; $PY scripts/colab/vm_full_sync.py push --dir $D --name $NAME $SYNCARGS 2>&1 | grep -a "FULLSYNC\|Error\|error" | tail -n 1 | cut -c1-240 | sed 's/^/[vfu] /'; }
answered() { cat $D/shard-*/results.jsonl 2>/dev/null | wc -l | tr -d ' '; }

# ---- the loop
t0=$(date +%s); lastsync=$t0; lastnote=$t0; SYNCPID=""; warned=0
while :; do
  PENDING=0; BUDGET=$(cat $ST/budget 2>/dev/null || echo $BUDGET0)
  suite=0
  if [ -f $SUITE/manifest.json ] && { [ -n "$DIARGS" ] || grep -aq "S0BSETUP DONE" logs/s0bsetup.log 2>/dev/null; }; then suite=1
  elif [ $(( $(date +%s) - t0 )) -gt $SUITE_WAIT ]; then
    FINISHED=1; say "V4FULL FAILED no rebuilt suite after $((SUITE_WAIT / 60)) min (see logs/s0bsetup.log)"; exit 1
  fi
  task $BIG own-final-dev 1 $OWNEVAL t_own
  k=0; while [ $k -lt $OF ]; do task $DIGB shard-$k $suite 1 t_shard $k; k=$((k + 1)); done
  now=$(date +%s)
  if [ $suite = 1 ] && [ $(( now - lastsync )) -ge $(( SYNC_MIN * 60 )) ] && { [ -z "$SYNCPID" ] || ! kill -0 $SYNCPID 2>/dev/null; }; then
    lastsync=$now; ( trap - EXIT; sync_push ) & SYNCPID=$!
  fi
  if [ $(( now - lastnote )) -ge ${NOTE_SEC:-600} ]; then
    lastnote=$now
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1)
    say "progress: $(answered) answers, $(ls $D/shard-*/DONE 2>/dev/null | wc -l | tr -d ' ') of $OF parts complete, $(running) jobs running, card ${used:-?} MiB, budget $BUDGET GB"
    if [ -n "$used" ] && [ "$used" -gt 79000 ] && [ $warned = 0 ]; then warned=1; say "NOTE the card is nearly full ($used MiB): a part may end out of memory (it is started again; the budget is lowered then)"; fi
  fi
  if [ $PENDING -eq 0 ] && [ "$(running)" -eq 0 ]; then break; fi
  if late; then
    say "END_EPOCH: the session's time is up; the parts are stopped where they are"
    for i in "${!JP[@]}"; do
      [ "${JP[$i]}" = 0 ] && continue
      kill -0 "${JP[$i]}" 2>/dev/null || continue
      kids=$(pgrep -P "${JP[$i]}" 2>/dev/null | tr '\n' ' ')
      kill -KILL "${JP[$i]}" 2>/dev/null; [ -n "$kids" ] && kill -TERM $kids 2>/dev/null
    done
    sleep ${KILL_WAIT:-8}; break
  fi
  sleep 5
done
[ -n "$SYNCPID" ] && wait $SYNCPID 2>/dev/null
done_parts=$(ls $D/shard-*/DONE 2>/dev/null | wc -l | tr -d ' ')
if [ "$done_parts" -ne "$OF" ]; then
  $PY scripts/colab/vm_full_sync.py clean --dir $D 2>&1 | cut -c1-200 | sed 's/^/[vfu] /'
  sync_push
  FINISHED=1; say "V4FULL PARTIAL $(answered) answers, $done_parts of $OF parts complete: the results so far are in the checkpoint repo; start the job again to go on"; exit 2
fi

# ---- 4. one run directory, scored by the kit
rm -rf $D/merged
$PY scripts/di_merge_shards.py --suite-dir $SUITE --out $D/merged --engine-name $ENGINE_NAME --supersede-errors $D/shard-* > logs/v4full_merge.log 2>&1 \
  || { tail -n 8 logs/v4full_merge.log | cut -c1-300; sync_push; fail "the parts could not be merged and scored (they are in the checkpoint repo)"; }
$PY - $D/merged $M/di/full_public_summary.json "$TAG" <<'PYEOF' | cut -c1-700
import collections, json, sys
m, out, tag = sys.argv[1:4]
s = json.load(open(m + "/scores.json"))
env = json.load(open(m + "/environment.json"))
status = collections.Counter(); tok = 0; first = None
with open(m + "/results.jsonl", encoding="utf-8") as f:
    for l in f:
        r = json.loads(l); status[r["status"]] += 1
        tok += ((r.get("response") or {}).get("usage") or {}).get("input_tokens") or 0
        first = first or r.get("started_utc")
summ = {"tag": tag, "engine": s.get("engine"), "edition": s.get("edition"), "complete": s["complete"], "completed": s["completed"], "counts": s["counts"],
        "result_lines": dict(status), "input_tokens": tok, "first_request_utc": first,
        "public_index": s["decision_index"], "raw_index": s["raw_index"], "scores": s.get("scores"),
        "areas": {a["id"]: {"skill": round(100 * a["skill"], 2), "raw": round(100 * a["raw"], 2), "n": a["n"]} for a in s["areas"]},
        "latency_ms_parts_sharing_one_card": s.get("latency_ms"), "suite": s.get("suite"), "generated_utc": s.get("generated_utc"),
        "engine_options": env.get("engine_options"), "model_source": env.get("model_source"), "runtime": env.get("runtime"),
        "parts": len(env.get("shards") or []), "superseded_error_lines": env.get("superseded_error_lines")}
json.dump(summ, open(out, "w"), indent=1, ensure_ascii=False)
print(f"[vfu] FULL PUBLIC RUN: public index {s['decision_index']} (raw {s['raw_index']}) | complete {s['complete']} | completed {s['completed']:,} | counts {s['counts']} | lines {dict(status)} | {tok:,} tokens read")
print("[vfu] areas (skill): " + "   ".join(f"{a['id']} {100 * a['skill']:.1f}" for a in s["areas"]))
PYEOF
[ -f $M/di/full_public_summary.json ] || say "NOTE no summary file (see logs/v4full_merge.log)"
[ -f $M/eval/final-dev/report.json ] && cp $M/eval/final-dev/report.json $M/di/eval_final-dev.json
up=1
if can_upload; then
  sync_push
  $PY scripts/colab/vm_full_sync.py final --dir $D --name $NAME --extra $M/di/full_public_summary.json $SYNCARGS > logs/v4full_final_sync.log 2>&1 || up=0
  grep -a "FULLSYNC" logs/v4full_final_sync.log | tail -n 1 | cut -c1-300 | sed 's/^/[vfu] /'
  grep -aq "FULLSYNC FINAL" logs/v4full_final_sync.log || up=0
fi
[ $up = 1 ] || say "upload NOT complete (the files are in $D/merged on this VM; the driver copies the small ones back)"
FINISHED=1
say "V4FULL DONE"
