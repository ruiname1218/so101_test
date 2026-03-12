#!/usr/bin/env bash
set -euo pipefail

cd /home/rui/lerobot
source /home/rui/.bashrc

python -u examples/gemini_to_so101/run.py \
  --camera-path /dev/video0 \
  --camera-width 640 \
  --camera-height 360 \
  --port /dev/ttyACM0 \
  --id my_so101_follower \
  --urdf-path /home/rui/lerobot/external/SO101/so101_new_calib.urdf \
  --action-model gemini-3.1-flash-lite-preview \
  --instruction "Move to grasp and securely hold the Rubik's Cube. Return zero motion if the cube is unclear or the scene looks unsafe." \
  --plan-steps 10 \
  --run-until-complete \
  --interval-s 0.8 \
  --settle-s 0.1 \
  --axis-step-limit-m 0.015 \
  --max-ee-step-m 0.05 \
  --execute \
  --keep-torque-on-exit
