#!/usr/bin/env bash
# Variant S2 (= S with the dodge bucket draining 0.15 laps/s instead of 0.1): 3 seeds in parallel, then situations.
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
MIX="0.35,0.15,0.2,0.1,0.2"
mkdir -p runs/rl/logs
tag=snap_S2
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag $tag --reward-variant S2 --episode-mix "$MIX" --total-steps 3000000 > runs/rl/logs/ppo_${tag}_seed$s.log 2>&1 &&
    "$PY" -m rl.eval_situations --runs runs/rl/ppo/$tag/seed$s >> runs/rl/logs/ppo_${tag}_seed$s.log 2>&1
    echo "done ppo $tag seed$s" ) &
done
wait
echo "all done"
