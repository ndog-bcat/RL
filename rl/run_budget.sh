#!/usr/bin/env bash
# Reward variant D ("budget", docs/rl_design_v2.md): PPO x 3 seeds, first with 60 s episodes only,
# then with the chase/idle/continuous episode mix 0.5/0.3/0.2, so the effect of the reward and of
# the episode mix can be read separately. Evaluation is always 60 s continuous (rl.evaluate).
#   bash rl/run_budget.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random 255 stop --reward-variant D > runs/rl/logs/baselines_D.log 2>&1
for tag_mix in "budget:" "budget_mix:0.5,0.3,0.2"; do
  tag=${tag_mix%%:*}; mix=${tag_mix#*:}
  for s in 0 1 2; do
    ( "$PY" -m rl.ppo --seed $s --tag $tag --reward-variant D --episode-mix "$mix" > runs/rl/logs/ppo_${tag}_seed$s.log 2>&1 &&
      "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/$tag/seed$s >> runs/rl/logs/ppo_${tag}_seed$s.log 2>&1
      echo "done ppo $tag seed$s" ) &
  done
  wait
done
