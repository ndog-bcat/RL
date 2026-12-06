#!/usr/bin/env bash
# Reward variant C ("dodge"): PWM 240/255 much dearer, direction reversals cheaper.
# Trains PPO x 3 seeds with the main hyperparameters, then evaluates them and
# re-evaluates the PPO `main` runs so both carry the new PWM>=240 share (fast_frac).
#   bash rl/run_dodge.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag dodge --reward-variant C > runs/rl/logs/ppo_dodge_seed$s.log 2>&1 &&
    "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/dodge/seed$s >> runs/rl/logs/ppo_dodge_seed$s.log 2>&1
    echo "done ppo dodge seed$s" ) &
done
"$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/main/seed0 runs/rl/ppo/main/seed1 runs/rl/ppo/main/seed2 > runs/rl/logs/ppo_main_reeval.log 2>&1
wait
