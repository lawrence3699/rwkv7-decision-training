#!/bin/bash
# One extra model directory of the main run on the Decision Index reasoning sample (two option orders), with the same
# "borrow the card" handshake as ft_disnap.sh, paired with the untrained model. For readings the progress marks do not
# give, e.g. the averaged weights (snap/best when it is the averaged copy). Report only.
#     jobs.start('extra', 'bash scripts/colab/ft_score_one.sh b best ema-s265')
# Start it only while ft_disnap.sh is idle (both use <run>/HOLD).
# BASE_TAG: the untrained run of the pair (default base-2o; the second full fine-tune uses v4p-base-auto-2o).
# Dry run on a laptop with the tiny model: W, RUNS, PY, ROWS and DIARGS as in phase_ft.sh.
W=${W:-/content/jev-v4}; cd $W || exit 1
TIER=$1; SNAP=$2; LABEL=$3; R=${RUNS:-runs}; M=$R/ft29-main-$TIER; DI=$R/di03-ft29; PY=${PY:-.venv/bin/python}
ROWS=${ROWS:-di/work/j5-reasoning10-n200.jsonl.gz}; tag=main-$TIER-$LABEL-2o; COPY=$M/.score-$LABEL
BASE_TAG=${BASE_TAG:-base-2o}; DIARGS=${DIARGS:-}
export PYTHONPATH=$W/src:$W/di/kit HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
[ -f $M/snap/$SNAP/ft_manifest.json ] || { echo "[extra] no snapshot $SNAP"; exit 1; }
[ -f $M/HOLD ] && { echo "[extra] the card is already borrowed (HOLD exists): try again later"; exit 1; }
trap 'rm -f $M/HOLD; rm -rf $COPY' EXIT
rm -rf $COPY && cp -r $M/snap/$SNAP $COPY          # a frozen copy: snap/best is replaced when a better one comes
$PY -c "import json; m = json.load(open('$COPY/ft_manifest.json')); print('[extra] $SNAP:', m.get('which'), 'weights, step', m.get('steps'), 'progress', m.get('progress'))"
touch $M/HOLD; t0=$(date +%s)
until [ -f $M/HOLDING ] || [ -f $M/report.json ] || [ $(( $(date +%s) - t0 )) -gt 1800 ]; do sleep 2; done
echo "[extra] card after $(( $(date +%s) - t0 ))s $(date '+%T')"
$PY scripts/di_run_shard.py --shard 0 --of 1 --rows $ROWS --suite-dir di/suite-0.3 --engine j5ft.di_engine:FtEngine --out $DI/$tag \
    --option model=$COPY --option orders=given,reverse $DIARGS > logs/ftdi_$tag.log 2>&1 \
  && $PY scripts/j5/head/di_subset_score.py --rows $ROWS --results $DI/$tag/results.jsonl --out $DI/$tag/proxy.json > logs/ftdi_${tag}_score.log 2>&1
rm -f $M/HOLD
echo "[extra] card returned $(date '+%T')"
[ -f $DI/$tag/proxy.json ] || { echo "[extra] FAILED"; tail -n 5 logs/ftdi_$tag.log; exit 1; }
mkdir -p $M/di
$PY scripts/j5/head/di_paired_bootstrap.py --rows $ROWS --a $DI/$BASE_TAG/results.jsonl --b $DI/$tag/results.jsonl --n 300 --out $M/di/${tag}__vs__$BASE_TAG.json > /dev/null \
  && $PY -c "import json; d=json.load(open('$M/di/${tag}__vs__$BASE_TAG.json')); print('[extra] paired $tag vs $BASE_TAG: %.2f -> %.2f | difference %+.2f (%+.2f .. %+.2f) | estimate %.1f -> %.1f' % (d['proxy_a'], d['proxy_b'], d['difference'], d['ci95'][0], d['ci95'][1], 7.2+0.82*d['proxy_a'], 7.2+0.82*d['proxy_b']))"
