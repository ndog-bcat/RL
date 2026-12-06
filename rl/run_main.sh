#!/usr/bin/env bash
# Main experiment: PPO vs DQN, 3 seeds each, 1M decisions, then 30-episode evaluation.
#   bash rl/run_main.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
STEPS=${STEPS:-1000000}
PAR=${PAR:-2}
mkdir -p runs/rl/logs
jobs=""
for s in 0 1 2; do jobs+="ppo $s"$'\n'; done
for s in 0 1 2; do jobs+="dqn $s"$'\n'; done
printf '%s' "$jobs" | xargs -P "$PAR" -L 1 bash -c \
  '"$0" -m rl.$1 --seed $2 --total-steps '"$STEPS"' --tag main > runs/rl/logs/$1_main_seed$2.log 2>&1; echo "done $1 seed$2"' "$PY"
"$PY" -m rl.evaluate --episodes 30 --baselines random 255 stop \
  --runs runs/rl/ppo/main/seed0 runs/rl/ppo/main/seed1 runs/rl/ppo/main/seed2 \
         runs/rl/dqn/main/seed0 runs/rl/dqn/main/seed1 runs/rl/dqn/main/seed2 \
  2>&1 | tee runs/rl/logs/eval_main.log
