# Homework 3 — DQN and Variants

This project contains implementations for Homework 3: Naive DQN, Double DQN, Dueling DQN, and a PyTorch Lightning conversion. It uses a small, self-contained GridWorld environment so you don't need external Gym dependencies.

Files of interest:
- `src/envs/gridworld.py` — simple GridWorld with modes: static, player, random
- `src/replay_buffer.py` — Experience replay buffer
- `src/models/dqn.py` — DQN and Dueling DQN network implementations (PyTorch)
- `src/agents/dqn_agent.py` — Agent implementing Naive, Double DQN training logic
- `src/train.py` — Training script (choose variant and mode)
- `src/train_pl.py` — PyTorch Lightning conversion
- `src/keras_model.py` — Keras model skeleton and conversion helper
- `src/reports/hw3_1_report.md` — short understanding report for HW3-1
- `requirements.txt` — Python dependencies

Quick start (PowerShell):

```powershell
python -m pip install -r requirements.txt
# Train naive DQN in static mode
python src\train.py --variant dqn --mode static --episodes 300

# Train Double DQN in player mode
python src\train.py --variant double --mode player --episodes 500

# Train Dueling DQN in player mode
python src\train.py --variant dueling --mode player --episodes 500

# Run the PyTorch Lightning trainer (same options)
python src\train_pl.py --variant dueling --mode random --max_epochs 50
```

See `src/reports/hw3_1_report.md` for the short write-up required by HW3-1.
