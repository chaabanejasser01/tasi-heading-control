# Heading control of a mobile robot: PD, Mamdani fuzzy logic and an MLP trained by imitation

A 133 kg differential-drive robot (Gazebo Harmonic, ROS 2 Jazzy) turns in place to a target
heading. Three controllers with the same inputs (heading error e and its rate de/dt) are compared
in the same 20 Hz loop: a PD regulator, a 25-rule Mamdani fuzzy controller, and an MLP
(2-32-32-1) trained to imitate the fuzzy controller.

Paper: [paper/TASI_Paper.pdf](paper/TASI_Paper.pdf)

## Contents

```
src/tasi_description/          robot model (amr_q3) and warehouse world
src/tasi_bringup/              launch files and Gazebo/ROS bridge config
src/tasi_control/              ROS 2 nodes: pid_controller.py, fuzzy_controller.py, nn_controller.py,
                               controller_base.py (common loop), collect_data.py (dataset recorder)
multilayer_perceptron_model/   everything about the MLP:
  fuzzy_dataset.csv            9,000 samples (turn, e, de/dt, ω) recorded from the fuzzy controller
  train_mlp.py                 training (split by turn 70/15/15, Adam, early stopping)
  mlp.pt, mlp.npz              trained weights (PyTorch, and NumPy for the robot)
  training_curves.npz          loss per epoch
  evaluate_mlp.py              NumPy vs PyTorch check, error over the input plane, timing
  linear_baseline.py           linear least-squares baseline
scripts/
  compare.sh                   closed-loop tests: 3 controllers x 30°, 90°, 170°
  plot_results.py              step-response metrics (rise, overshoot, settling, IAE)
  paper_figures.py             figures of the paper
results/                       CSV logs of every Gazebo test used in the paper
paper/                         paper (PDF and Word) and its figures
```

## Setup

```bash
colcon build && source install/setup.bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Reproduce

```bash
# simulation (gui:=false for headless)
ros2 launch tasi_bringup sim.launch.py

# one step test with a given controller (in another terminal)
ros2 run tasi_control pid --ros-args -p kp:=3.0 -p kd:=0.2 -p step_deg:=90.0
ros2 run tasi_control fuzzy --ros-args -p step_deg:=90.0
ros2 run tasi_control nn --ros-args -p step_deg:=90.0

# dataset, training and offline evaluation
ros2 run tasi_control collect --ros-args -p n_steps:=150 -p out:=multilayer_perceptron_model/fuzzy_dataset.csv
.venv/bin/python multilayer_perceptron_model/train_mlp.py
.venv/bin/python multilayer_perceptron_model/linear_baseline.py
source /opt/ros/jazzy/setup.bash && .venv/bin/python multilayer_perceptron_model/evaluate_mlp.py

# closed-loop comparison (starts Gazebo itself) and paper figures
bash scripts/compare.sh
source /opt/ros/jazzy/setup.bash && .venv/bin/python scripts/paper_figures.py
```

## Main results

| Test | PD | Fuzzy | MLP |
|---|---|---|---|
| 90° turn, settling time | 1.35 s | 1.45 s | 1.50 s |
| 170° turn, overshoot | 22.3 % | 0.2 % | 0 % |
| 170° turn, settling time | 3.40 s | 2.00 s | 2.05 s |
| Time per command | — | 0.67 ms | 0.013 ms |

MLP vs fuzzy on the 22 test turns: RMSE 0.051 rad/s, R² = 0.998 (linear baseline: R² = 0.922).
