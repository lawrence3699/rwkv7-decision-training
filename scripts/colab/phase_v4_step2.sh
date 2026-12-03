#!/bin/bash
# Step 2 of phase_v4c.sh as the session of 2026-11-30 runs it (the VM's logs/v4_score_script names this file; it was
# put there while arm hi trained). What it sets, and why:
#   PAR=5         phase_v4c.sh exported 8. One own-splits run holds about 30 GB of the card and one leaderboard-sample
#                 run about 8.7 GB (measured in step 0 and on 2026-11-28): eight at once would not fit into 80 GB.
#   BASE_FIRST=1  the untrained model's runs, then arm lo, then arm hi: arm lo is complete first.
#   CUTOFF        396 minutes after the session's start (the driver closes it at 404, 74 credits): what is not
#                 finished then is stopped and set aside, and the report is written from what is complete.
#   END_EPOCH     three minutes later: the last moment to wait for an upload.
# ARMS and NO_TRAIN=1 come from phase_v4c.sh.
export PAR=${STEP2_PAR:-5} BASE_FIRST=1 CUTOFF=${STEP2_CUTOFF:-1795997001}
export END_EPOCH=$((CUTOFF + 180))
exec bash scripts/colab/phase_v4b.sh
