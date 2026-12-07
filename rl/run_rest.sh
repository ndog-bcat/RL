#!/usr/bin/env bash
# Reward variant G (docs/rl_design_v2.md section 12): F plus resting cats that ambush when the toy comes close
# (idle episodes 10-30 s with a resting cat; half of the other cat episodes add one). Mix 0.35/0.25/0.2/0.2,
# 3M decisions. PPO x 3 seeds.
#   bash rl/run_rest.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random --reward-variant G > runs/rl/logs/baselines_G.log 2>&1
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag rest_mix --reward-variant G --episode-mix "0.35,0.25,0.2,0.2" --total-steps 3000000 > runs/rl/logs/ppo_rest_mix_seed$s.log 2>&1 &&
    "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/rest_mix/seed$s >> runs/rl/logs/ppo_rest_mix_seed$s.log 2>&1
    echo "done ppo rest_mix seed$s" ) &
done
wait
