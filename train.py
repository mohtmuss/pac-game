"""
Train the DQN agent to play the maze game.

    python train.py                  # 300 games (a few minutes)
    python train.py --episodes 600   # train longer

Saves:
    models/dqn_maze.npz    the best agent so far (main.py plays with this)
    training_log.csv       one row per game, so you can see it improve
    training_curve.png     the learning curve (needs matplotlib)
"""
import argparse
import csv
import os
import time

import numpy as np

from agent import DQNAgent
from env import MazeEnv, PER_ACTION, N_GLOBAL
from settings import BASE_DIR, MAX_LEVEL, FIRST_LEVEL_FRUITS, EXTRA_FRUITS_PER_LEVEL

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "dqn_maze.npz")
LOG_PATH = os.path.join(BASE_DIR, "training_log.csv")
PLOT_PATH = os.path.join(BASE_DIR, "training_curve.png")

# Exploration: start fully random, slowly trust the network more
EPS_START, EPS_END, EPS_DECAY_STEPS = 1.0, 0.05, 30_000
WARMUP_STEPS = 1_000          # collect some experience before learning
EVAL_EVERY, EVAL_GAMES = 25, 20
ALL_FRUIT = sum(FIRST_LEVEL_FRUITS + i * EXTRA_FRUITS_PER_LEVEL for i in range(MAX_LEVEL))


def evaluate(agent, games, seed=12345):
    """Play without random moves on the same set of games every time, for a fair score."""
    env = MazeEnv(seed=seed)
    fruit, wins = [], 0
    for _ in range(games):
        state, done = env.reset(), False
        while not done:
            state, _, done = env.step(agent.act(state, env.valid_actions()))
        fruit.append(env.score)
        wins += env.won
    return float(np.mean(fruit)), wins / games


def save_plot(log, evals):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(pip install matplotlib to also get training_curve.png)")
        return
    episodes = [row["episode"] for row in log]
    fruit = [row["fruit"] for row in log]
    window = 20
    avg = [np.mean(fruit[max(0, i - window + 1):i + 1]) for i in range(len(fruit))]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(episodes, fruit, color="#9db4d9", linewidth=1, label="fruit eaten (each training game)")
    ax.plot(episodes, avg, color="#1f4e9c", linewidth=2.5, label=f"average of last {window}")
    if evals:
        ax.scatter([e[0] for e in evals], [e[1] for e in evals], color="#e07b00", zorder=3,
                   label="test games (no random moves)")
    ax.axhline(ALL_FRUIT, color="#3a9d5d", linestyle="--", linewidth=1)
    ax.text(episodes[0], ALL_FRUIT + 0.8, f"all {ALL_FRUIT} fruit = win", color="#3a9d5d", fontsize=9)
    ax.set_xlabel("training game")
    ax.set_ylabel("fruit eaten")
    ax.set_title("DQN learning to play the maze game")
    ax.set_ylim(0, ALL_FRUIT + 5)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=120)
    print(f"Saved {PLOT_PATH}")


def train(episodes=300, seed=0, on_update=None, should_stop=None):
    """
    on_update(agent, info): called after every practice game, so a game window
        can play with the newest brain (see main.py).
    should_stop(): return True to stop early (e.g. the window was closed).
    """
    env = MazeEnv(seed=seed)
    agent = DQNAgent(PER_ACTION, N_GLOBAL, seed=seed)
    os.makedirs(MODEL_DIR, exist_ok=True)

    log, evals = [], []
    best = (-1, -1)
    last_test = None
    total_steps = 0
    start_time = time.time()

    for episode in range(1, episodes + 1):
        if should_stop and should_stop():
            print("Training stopped.")
            return
        state, done = env.reset(), False
        episode_reward = 0.0

        while not done:
            epsilon = max(EPS_END, EPS_START - (EPS_START - EPS_END) * total_steps / EPS_DECAY_STEPS)
            action = agent.act(state, env.valid_actions(), epsilon)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done, env.valid_actions())
            if total_steps >= WARMUP_STEPS:
                agent.learn()
            state = next_state
            episode_reward += reward
            total_steps += 1

        log.append({"episode": episode, "fruit": env.score, "level": env.level,
                    "won": int(env.won), "reward": round(episode_reward, 2),
                    "epsilon": round(epsilon, 3), "total_steps": total_steps})

        if episode % 10 == 0:
            last = log[-10:]
            print(f"game {episode:4d} | fruit {np.mean([r['fruit'] for r in last]):5.1f}/{ALL_FRUIT}"
                  f" | level {np.mean([r['level'] for r in last]):.1f}"
                  f" | wins {sum(r['won'] for r in last):2d}/10"
                  f" | explore {epsilon:.2f} | {time.time() - start_time:5.0f}s")

        if episode % EVAL_EVERY == 0 or episode == episodes:
            fruit, win_rate = evaluate(agent, EVAL_GAMES)
            evals.append((episode, fruit))
            last_test = (fruit, win_rate)
            note = ""
            if (win_rate, fruit) > best:
                best = (win_rate, fruit)
                agent.save(MODEL_PATH)
                note = "  <- best so far, saved"
            print(f"   TEST after {episode} games: fruit {fruit:.1f}/{ALL_FRUIT}, "
                  f"won {win_rate:.0%} of {EVAL_GAMES}{note}")

        if on_update:
            on_update(agent, {"episode": episode, "episodes": episodes, "epsilon": epsilon,
                              "test": last_test, "done": False})

    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        writer.writeheader()
        writer.writerows(log)
    print(f"Saved {LOG_PATH}")
    save_plot(log, evals)
    print(f"Best agent saved to {MODEL_PATH}")

    if on_update:  # finish by handing over the best version, not just the last one
        on_update(DQNAgent.load(MODEL_PATH), {"episode": episodes, "episodes": episodes,
                                             "epsilon": 0.0, "test": last_test, "done": True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300, help="how many games to train on")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.episodes, args.seed)
    print("Now run:  python main.py --load   (to watch this trained AI)")


if __name__ == "__main__":
    main()
