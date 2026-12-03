#!/bin/bash
# CPU flow test of the whole output-block pipeline with a TINY random RWKV-7 (official modeling code, 4 layers x 64).
# It checks that the pipeline runs and agrees with itself; it says nothing about the real model.
#
#   scripts/j5/head/smoke_tiny.sh <ref-dir> [corpus-dir] [work-dir]
#     ref-dir     a directory that contains the package rwkv7_ref/ (modeling_rwkv7.py, configuration_rwkv7.py of the
#                 official model repo, plus an empty __init__.py)
#     corpus-dir  default data/pool-j5/head-corpus-v3
#
# Steps: unit test -> feature caches (train, mirrored train, dev, sel, gate, cal) -> cached training of three head
# sizes -> kill-and-resume of cached training -> online training -> kill-and-resume of online training ->
# serving vs training (+ Decision Index engine checks) -> fold export -> text export.
set -euo pipefail
REF=$1; CORPUS=${2:-data/pool-j5/head-corpus-v3}; W=${3:-$(mktemp -d)}
PY=${PY:-.venv/bin/python}; H=scripts/j5/head
TINY="--tiny-ref-dir $REF --device cpu"
export PYTHONPATH="src:di/kit${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$W"; echo "work dir: $W"

same() {          # same <a.pt> <b.pt>: every tensor of the two head files is bit-identical
  $PY - "$1" "$2" <<'EOF'
import sys, torch
a, b = (torch.load(p, map_location="cpu", weights_only=True)["state_dict"] for p in sys.argv[1:3])
assert a.keys() == b.keys(), "different parameters"
bad = [k for k in a if not torch.equal(a[k], b[k])]
assert not bad, f"tensors differ: {bad[:3]}"
print(f"  bit-identical: {len(a)} tensors")
EOF
}

kill_then_resume() {   # kill_then_resume <ckpt file> <command...>: kill -9 at the first checkpoint, then run to the end
  local ck=$1; shift
  "$@" > "$W/killed.log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null && [ ! -f "$ck" ]; do sleep 0.2; done
  if kill -9 $pid 2>/dev/null; then wait $pid 2>/dev/null || true; echo "  killed at the first checkpoint"; else echo "  WARNING: finished before it could be killed"; fi
  "$@" > "$W/resumed.log" 2>&1
  grep -q "resumed" "$W/resumed.log" && echo "  resumed from the checkpoint" || echo "  WARNING: the second run did not report a resume"
}

echo "== 1. unit test"
$PY $H/test_backbone_tiny.py --ref-dir "$REF" | tail -3

echo "== 2. feature caches"
X="$PY $H/extract_features.py $TINY --max-tokens 3000 --skip-over-limit --max-pre-tokens 16000 --max-ans-tokens 8000 --shard 200"
$X --requests $CORPUS/mini.jsonl --every 300 --solo-share 0.5 --out $W/c/train > $W/x.log
$X --requests $CORPUS/mini.jsonl --every 300 --solo-share 0.5 --perm reverse --out $W/c/train-rev >> $W/x.log
for s in dev_seen:dev:150 heldout_sel:sel:60 heldout_gate:gate:60 cal:cal:80; do
  IFS=: read f n e <<< "$s"
  $X --requests $CORPUS/$f.jsonl --every $e --solo-share 1.0 --out $W/c/$n >> $W/x.log
done
for s in dev_seen:dev:150 heldout_sel:sel:60; do
  IFS=: read f n e <<< "$s"
  $X --requests $CORPUS/$f.jsonl --every $e --solo-share 1.0 --perm reverse --out $W/c/$n-rev >> $W/x.log
done
$PY - "$W" <<'EOF'
import json, sys, pathlib
for d in sorted(pathlib.Path(sys.argv[1], "c").iterdir()):
    i = json.load(open(d / "info.json"))
    print(f"  {d.name:10s} questions {i['questions']:>5,}  cue {i['cue']}  opt_rule {i['opt_rule']}  layouts {i['layouts_used']}")
    assert i["cue"] == "paren" and i["opt_rule"] == "v3"
EOF

EVAL="--dev $W/c/dev --sel $W/c/sel --gate $W/c/gate --cal $W/c/cal --reversed $W/c/dev-rev $W/c/sel-rev"
echo "== 3. cached training: fold / final / set"
for m in fold final set; do
  $PY $H/train_cached.py --mode $m --train $W/c/train --train-alt $W/c/train-rev $EVAL --epochs 4 --bs 32 --d 64 \
      --ckpt-every 3 --device cpu --out $W/r/$m > $W/r-$m.log 2>&1 || { tail -20 $W/r-$m.log; exit 1; }
  $PY -c "import json,sys; r=json.load(open('$W/r/$m/report.json')); print('  $m: trained', r.get('trainable_params'), 'params, steps', r.get('steps'), 'opt_rule', r.get('opt_rule'))"
done

echo "== 4. cached training: kill and resume (final)"
kill_then_resume $W/r/final-k/ckpt.pt $PY $H/train_cached.py --mode final --train $W/c/train --train-alt $W/c/train-rev $EVAL \
    --epochs 4 --bs 32 --d 64 --ckpt-every 3 --device cpu --out $W/r/final-k
same $W/r/final/output_block.pt $W/r/final-k/output_block.pt

ON="$PY $H/train_online.py $TINY --requests $CORPUS/mini.jsonl --limit-requests 240 $EVAL --modes fold,final,set --d 64 --epochs 1
    --window 60 --save-every 1 --eval-every 2 --min-questions 16 --max-tokens 3000 --max-pre-tokens 16000 --max-ans-tokens 8000"
echo "== 5. online training (two-option questions in both orders)"
$ON --out $W/o/a > $W/o-a.log 2>&1 || { tail -20 $W/o-a.log; exit 1; }
grep -E "second|pairs|window" $W/o-a.log | tail -2 || true

echo "== 6. online training: kill and resume"
kill_then_resume $W/o/b/ckpt.pt $ON --out $W/o/b
for m in fold final set; do same $W/o/a/output_block_$m.pt $W/o/b/output_block_$m.pt; done

echo "== 7. serving vs training, Decision Index engine"
$PY $H/check_serving.py $TINY --cache $W/c/sel --head $W/r/final/output_block.pt --report $W/r/final/report.json \
    --limit 200 --engine 2>&1 | tail -12

echo "== 8. fold export"
$PY $H/export_fold.py $TINY --head $W/r/fold/output_block.pt --report $W/r/fold/report.json \
    --requests $CORPUS/heldout_gate.jsonl --limit 60 --out $W/r/fold/export 2>&1 | tail -6

echo "== 9. text export"
$PY $H/export_text.py --requests $CORPUS/mini.jsonl --limit 500 --out $W/text/mini.jsonl --sample-txt $W/text/sample.txt | tail -1
echo "SMOKE PASS ($W)"
