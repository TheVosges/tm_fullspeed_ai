# TrackMania Fullspeed AI (TMRL)

Reinforcement learning experiments for **TrackMania 2020** (Fullspeed tracks) built with the [TMRL](https://github.com/trackmania-rl/tmrl) framework (`SAC` / custom actor-trainer pipeline) for the university *AI in Games* (`P_AI_w_grach`) project.

## Demo Video

[![Watch TrackMania Fullspeed AI Demo on YouTube](https://img.youtube.com/vi/WfdLXEpmhFo/hqdefault.jpg)](https://youtu.be/WfdLXEpmhFo)

> [Watch the demo video on YouTube](https://youtu.be/WfdLXEpmhFo)

## Preview

![TrackMania Fullspeed AI Training](Przechwytywanie.JPG)

![Best Run / Evaluation](best_sd.JPG)

## Repository Contents

- `custom_actor_module.py` — Customized TMRL `Server` / `Trainer` / `RolloutWorker` pipeline
- `Actor.py` — PyTorch `Actor` prototype using `tmrl.network.Network`
- `Trainer.py` — Custom `TrainingAgent` skeleton
- `CustomTackmaniaEnv.py` — Custom `GenericGymEnv` wrapper
- `main.py` — Training loop entry point
- `notes.txt` — Weights & Biases (`wandb`) training run links
- `Bryłkowski Arkadiusz - Prezentacja.pptx` — Project presentation slides

## Running the TMRL Pipeline

```bash
python custom_actor_module.py --server
python custom_actor_module.py --trainer
python custom_actor_module.py --worker
```
