# DWA Race Duel (PyBullet)

Two-player racing mini-game in PyBullet: each player moves a target cross, and a local DWA planner drives the ball along curved trajectories to reach the target. First to reach the opposite short side wins.

## Install

From repo root:

```bash
pip install -r requirements.txt
```

## Run

From repo root:

```bash
python game/dwa_race_duel.py
```

## Controls (20cm per key press)

- **Player 1 (Green)**: `W/A/S/D`
- **Player 2 (Purple)**: Arrow keys `↑/↓/←/→`

Each key press moves that player's target cross by **0.20m**.

## Win condition

First ball to reach the opposite short side (positive X end) wins. Winner is printed in the terminal.

## Map randomization / reproducibility

- Random map every run: omit `--seed`
- Reproducible map: pass `--seed N`

Example:

```bash
python game/dwa_race_duel.py --seed 123
```

## Keyboard input note (Windows)

Default keyboard mode uses Windows global key polling (no PyBullet focus required).
If you prefer classic PyBullet event mode:

```bash
python game/dwa_race_duel.py --keyboard_mode pybullet
```

