#!/usr/bin/env bash
# One-factor-at-a-time hyperparameter comparison around the `main` configuration.
# Each job trains 3 seeds' worth (one seed per line) and evaluates on 30 fixed eval episodes.
#   bash rl/run_sweep.sh            (from the repository root)
#
# Decision-period runs keep the same simulated time (1M decisions at 2 toy steps)
# and the same ~13 s discount horizon: gamma^(1/repeat) matched per decision.
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
PAR=${PAR:-3}
mkdir -p runs/rl/logs
{
for s in 0 1 2; do
  echo "dqn lr3e-4 $s --lr 3e-4"
  echo "dqn target250 $s --target-period 250"
done
for s in 0 1 2; do
  echo "ppo ar1 $s --action-repeat 1 --gamma 0.995 --total-steps 2000000"
  echo "ppo gamma0.95 $s --gamma 0.95"
  echo "ppo gamma0.995 $s --gamma 0.995"
  echo "ppo ent0 $s --ent-coef 0"
  echo "ppo ent0.05 $s --ent-coef 0.05"
  echo "ppo ar4 $s --action-repeat 4 --gamma 0.98 --total-steps 500000"
done
} | xargs -P "$PAR" -L 1 bash -c '
  algo=$1 tag=$2 seed=$3; shift 3
  "$0" -m rl.$algo --seed $seed --tag $tag "$@" > runs/rl/logs/${algo}_${tag}_seed${seed}.log 2>&1 &&
  "$0" -m rl.evaluate --episodes 30 --runs runs/rl/$algo/$tag/seed$seed >> runs/rl/logs/${algo}_${tag}_seed${seed}.log 2>&1
  echo "done $algo $tag seed$seed"' "$PY"
