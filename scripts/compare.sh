#!/usr/bin/env bash
# Runs PD, fuzzy and MLP on 30/90/170 deg steps (headless Gazebo) -> results/cmp_*.csv
set -e
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source install/setup.bash

setsid ros2 launch tasi_bringup sim.launch.py gui:=false > /dev/null 2>&1 &
SIM=$!
trap 'kill -9 -- -$SIM 2>/dev/null || true' EXIT
sleep 20

for step in 30 90 170; do
  for ctrl in pid fuzzy nn; do
    args="-p step_deg:=$step.0 -p duration:=6.0 -p out:=results/cmp_${ctrl}_${step}.csv"
    [ "$ctrl" = pid ] && args="$args -p kp:=3.0 -p ki:=0.0 -p kd:=0.2"
    ros2 run tasi_control $ctrl --ros-args $args 2>&1 | tail -1
    sleep 2
  done
  python3 scripts/plot_results.py results/cmp_{pid,fuzzy,nn}_${step}.csv \
      -o results/cmp_step${step}.png -t "Heading step of ${step}°: PD vs fuzzy vs neural network"
done
