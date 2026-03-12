#!/usr/bin/env bash
set -euo pipefail

cd /home/rui/lerobot
source /home/rui/.bashrc

python -u examples/gemini_to_so101/run.py \
  --camera-path /dev/video0 \
  --camera-width 640 \
  --camera-height 360 \
  --action-model gemini-3.1-flash-lite-preview \
  --instruction "Move to grasp and securely hold the Rubik's Cube. Return zero motion if the cube is unclear or the scene looks unsafe." \
  --plan-steps 6 \
  --axis-step-limit-m 0.01 \
  --max-steps 12
