# Maze Game: Reinforcement Learning in Pygame

A maze game I built in Python with **pygame**, where the player and the enemies are controlled by **reinforcement-learning AIs**. The player AI learns to collect fruit and dodge enemies; an enemy "coach" AI learns when its team should **attack** the player and when it should **defend** the fruit. A side panel shows what both AIs are thinking in real time.

I wrote the neural networks and the Deep Q-Learning (DQN) algorithm from scratch in **NumPy**, with no machine-learning framework.

![The game with the thinking panel](docs/screenshot.png)

*The player AI (green) is **escaping**: its arrows show how good each direction looks. The enemy coach chose **2 ATTACK / 1 DEFEND**: one attacker chases, one cuts the player off, and the defender guards a fruit (blue ring).*

---

## Table of contents

- [Features](#features)
- [Quick start](#quick-start)
- [How the game works](#how-the-game-works)
- [Project structure](#project-structure)
- [How I built it, step by step](#how-i-built-it-step-by-step)
- [The AI in detail](#the-ai-in-detail)
- [Results](#results)
- [Training your own AIs](#training-your-own-ais)
- [Settings you can change](#settings-you-can-change)
- [What I learned](#what-i-learned)
- [Ideas for later](#ideas-for-later)

---

## Features

- **Play it yourself or watch an AI play.** Pick `YOU` or `AI` in the menu.
- **1 to 4 enemies**, each starting from its own corner of the maze, on **Easy, Medium or Hard**.
- **An enemy team that plans.** About once a second, a coach AI decides how many enemies attack and how many defend.
- **A thinking panel** that shows how the player AI scores each direction, what it's trying to do and why, plus the enemy coach's plan and the options it weighed.
- **Training mode**: watch both AIs learn against each other in the game window, with fast-forward up to max speed.
- **DQN written from scratch** in NumPy: replay buffer, target network, Double DQN, Huber loss, Adam optimizer and action masking.
- 5 levels, 3 lives, no timer. Clear all the fruit to win.

---

## Quick start

**Requirements:** Python 3.9+.

```bash
pip install -r requirements.txt      # pygame and numpy
python main.py
```

**Menu:** UP/DOWN chooses a row, LEFT/RIGHT changes it, ENTER starts.

| Row | Options |
|---|---|
| PLAYER | `YOU` (keyboard) or `AI` (the trained player AI) |
| DIFFICULTY | `EASY`, `MEDIUM`, `HARD` |
| ENEMIES | `1` to `4` |

**Controls**

| Key | What it does |
|---|---|
| Arrow keys / WASD | Move. Press once and you keep going until a wall. Press a direction early and you turn at the next opening. |
| V | Hide/show the thinking arrows and paths on the maze |
| + / - | Speed up / slow down (AI mode and training) |
| P | Pause (AI mode and training) |
| ENTER | Play again after a game ends |
| ESC | Back to the menu (or quit from the menu) |

**Training mode**

```bash
python main.py --train         # both AIs learn while you watch (continues saved training)
python main.py --train --new   # start training from zero
```

---

## How the game works

- The maze is **28 × 32 tiles**. You start at the bottom middle, and the side tunnels wrap around to the other side.
- Each level has fruit (apples, oranges, lemons) on random open tiles. Level 1 has 5 fruit, and every level adds 3 more. **Eat all the fruit to clear the level**, and clear level 5 to win (55 fruit total).
- **There is no timer.** You play until you clear everything or run out of lives.
- **You have 3 lives.** When an enemy touches you, you lose a life and everyone goes back to their start spots. The fruit you already ate stays eaten.
- **Enemies** start in the middle box, the top-left corner, the top-right corner and the bottom-right corner (in that order, depending on how many you pick). They go back there at the start of every level.

**Difficulty.** The enemies always use the same trained AI. Difficulty changes how fast they move compared to you, and how often they make a random move (a "mistake") instead of the planned one:

| Difficulty | Enemy speed | Mistakes |
|---|---|---|
| Easy | 55% of yours | 50% |
| Medium | 65% | 30% |
| Hard | 80% | 10% |

Each extra enemy slows all of them down by another 7% of your speed, because they hunt as a team and would be unbeatable otherwise.

---

## Project structure

```
maze_game/
├── main.py          # menu, game loop, smooth movement, starts training mode
├── settings.py      # all the numbers you might want to change
├── maze.py          # the maze grid (LAYOUT) + drawing the maze image
├── fruit.py         # drawing apples, oranges and lemons
├── env.py           # the game rules as an "environment" for the AIs + what the player AI sees
├── agent.py         # the DQN: neural network, replay buffer, learning (NumPy only)
├── enemy_team.py    # the enemy coach (attack/defend plans) + path-finding for each enemy
├── match.py         # playing: you or the player AI vs the trained enemy team
├── trainer.py       # training mode: player AI and coach learn while they play
├── thinking.py      # turns the AIs' numbers into explanations for the panel
├── view.py          # draws everything: maze, characters, score bar, stats, thinking panel
├── assets/
│   └── maze.png     # the maze image
├── pretrained/
│   ├── player.npz   # the trained player AI
│   └── coach.npz    # the trained enemy coach
└── docs/
    └── screenshot.png
```

---

## How I built it, step by step

I built this in stages. Each one added a feature or fixed something that didn't feel right.

### 1. Turning a maze image into a game

I started with a maze image (`assets/maze.png`, 224 × 256 pixels). To use it as a real game map, I converted it into a grid:

1. I **flood-filled** the black corridor pixels starting from a spot I knew was a corridor. Everything reachable is "path", and the black areas inside walls aren't.
2. I split the image into **8 × 8 pixel tiles** (28 × 32 tiles). A tile counts as open only if all 64 of its pixels are corridor.
3. I saved the result as a text grid in `maze.py`, with `#` for walls, `.` for paths and `P` for the player start.

The game draws the original image scaled up 3× (so it looks exactly like the picture) and uses the grid for walls and collisions. I checked that every open tile lines up with the corridors in the image.

### 2. Movement

Everything moves **tile by tile** on the grid, but it's drawn sliding smoothly between tiles. I went through a few versions of keyboard movement and kept the classic arcade style:

- Press a direction **once** and you keep moving until you hit a wall.
- Press a direction **early** (for example DOWN while going LEFT) and it's remembered, so you turn as soon as there's an opening.

### 3. Fruit, levels and the score bar

Fruit spawns on random open tiles. The top bar shows fruit eaten, the level, fruit left and lives. Messages like `LEVEL 1 CLEAR!`, `CAUGHT!` and `GAME OVER` appear over the maze.

### 4. My first AI: a DQN that plays alone

The main goal of the project was a player that **learns** to play. I used **Deep Q-Learning (DQN)**: a neural network looks at the game and estimates a *Q-value* for each move, meaning "how much total reward will I get if I go this way and keep playing well?" The AI picks the move with the highest Q-value.

I made a fast, invisible version of the game (`env.py`) where the AI can play thousands of games, and I wrote the DQN myself in NumPy (`agent.py`). I checked my backpropagation against numerical gradients to make sure the math was right.

**First problem: the AI got stuck going back and forth.** While training (with a few random moves mixed in), it won 9 or 10 games out of 10. In test games with no random moves, it often bounced between 2 tiles until time ran out. The network had **4 separate outputs** (one per direction), so it had to learn LEFT, RIGHT, UP and DOWN separately, and they came out inconsistent.

**Fix: one shared network that scores each direction.** It takes one direction's information plus some information about the level and outputs one Q-value. I run it 4 times, once per direction. Whatever it learns about "left" automatically applies to "right" too. After this change, it won **100% of test games** in about 250 training games.

### 5. Watching it learn

Training in the terminal was just numbers, so I moved it into the game window. Every game on screen is a real training game. It starts out moving randomly and gets better as you watch. You can fast-forward with `+`, up to `MAX`.

### 6. Adding an enemy, and an arms race

I added an enemy that is also an AI, and both learned at the same time. They took turns getting better:

- The **enemy learned first** and caught the player about 80% of the time.
- Then the **player caught up**, collecting fruit while dodging, and won up to about 28%.
- Then the enemy adapted again.

**Problem: the enemy learned to camp.** Instead of chasing, it sat near the fruit until the player ran out of time. A simple "always chase" rule actually caught the player more often. I fixed this with the rewards: time-outs cost the enemy too, and it got a small reward every time it moved closer to the player (*reward shaping*). After that, it actually hunted.

### 7. More enemies, no timer, lives

I added 1 to 4 enemies, each starting from its own spot, and removed the timer. The enemies could see each other and which of them was closest to the player. They **learned to trap the player from two sides in a corridor**, which was great, but with one life it made 3 or 4 enemies nearly impossible to beat. So I added **3 lives** and made each extra enemy a bit slower.

### 8. A smarter player AI

Against 2 or more enemies, the player AI started dithering again. It only knew how far the nearest enemy was in each direction, so with enemies on both sides, every direction looked equally bad. I measured it turning straight back 39 to 52% of the time.

I gave it better information for each direction:

- **Safe room:** how much of the maze it can reach before any enemy can if it goes that way. Corridors that are closing in look bad, and open space looks good.
- **Safe fruit:** the nearest fruit it can reach before an enemy does.
- **Been there:** whether it visited that tile in the last 8 moves. Stepping back onto one also costs a little reward.

After retraining, it turned straight back only about 10% of the time, and against 2 enemies it went from **0% to 90% wins** (on Medium, with 3 lives, against that version of the enemies).

### 9. The enemy coach: attack or defend

I wanted the enemies to make real decisions, so I split them into two levels:

- **The coach (an AI).** About once a second, it decides how many enemies **ATTACK** and how many **DEFEND**. With 4 enemies, it can choose 0, 1, 2, 3 or 4 attackers.
- **Each enemy (path-finding).** It moves along the shortest path to its job:
  - **Attackers:** the closest one chases the player, the next one cuts the player off a few tiles ahead on its way to the fruit it wants, then chase, cut off, and so on.
  - **Defenders:** each guards a different fruit near the player. It stands 2 tiles out from the fruit, between the fruit and the player, and strikes if the player comes close.

This split is called *hierarchical* decision-making. The AI makes the strategy decision, and simple path-finding carries it out.

**Problem: stand-offs.** At first the defenders sat right on the fruit. Once every remaining fruit had a guard on it, the player AI waited forever, and so did the enemies. I fixed it in three ways:

1. **Smarter guarding.** Defenders stand between the player and the fruit instead of on it, so the fruit can still be reached from another side.
2. **Hunger for the player AI.** After 60 steps without eating, every step costs extra reward, and the AI can see how hungry it is, so it takes more risks instead of hiding.
3. **A stand-off rule.** If nobody eats for about 11 seconds, at least half the enemy team has to attack. This is a game rule on top of the coach's decisions, like the timers in classic arcade games.

After this, stand-offs went from 20 to 65% of games to about 0%.

### 10. The thinking panel

I wanted to *see* how the AIs decide, not just the result. `thinking.py` reads the AIs' numbers and turns them into the panel:

- **Player AI:**
  - An intent label: `GOING FOR FRUIT`, `ESCAPING`, `RISKY FRUIT RUN` or `FINDING A SAFE WAY`.
  - A compass of arrows and a bar for each direction. Longer and greener means the AI likes that move more.
  - "WHY" lines with the information behind the choice (fruit distance, nearest enemy, safe room, hunger).
- **Enemy team:**
  - The current plan, like `2 ATTACK 1 DEFEND`.
  - A bar for every option the coach considered.
  - A countdown to the next plan, and each enemy's job.
- **On the maze:**
  - Direction arrows around the player AI, and green dots to the fruit it's heading for.
  - Red dots for attacker paths, and blue dots and rings for guarded fruit.
  - An ATTACK or DEFEND tag above each enemy.

### 11. Smooth enemies

Enemies are slower than the player, so in the game they move on some steps and wait on others. Drawn tile by tile, that looked like stop-and-go. Each enemy now has a "glider" that slides it at a steady speed equal to its average pace. If it falls behind, it catches up a little. I measured enemies being frozen mid-trip in **45% of frames before, and 0% after**.

---

## The AI in detail

### The DQN (`agent.py`)

Everything here is written with NumPy only.

| Part | What it does |
|---|---|
| **Network** | Fully connected, input → 64 → 64 → 1, with ReLU. One shared network scores every option. |
| **Replay buffer** | Stores the last 100,000 experiences (state, action, reward, next state). Learning uses random batches of 64, which breaks up the correlation between consecutive moves. |
| **Bellman target** | Pushes `Q(state, action)` toward `reward + γ · Q(next state, best action)`, with γ = 0.95. |
| **Target network** | A frozen copy used for the target, re-synced every 1,000 learning steps (500 for the coach), so the network isn't chasing a moving target. |
| **Double DQN** | The main network picks the best next action and the target network scores it, which reduces over-estimation. |
| **Loss & optimizer** | Huber loss (stable with large errors), and Adam with learning rate 0.0005 and gradient clipping. |
| **Action masking** | Moves into walls get a Q-value of −∞, so the AI never picks them. |
| **Exploration** | ε-greedy: it starts at 100% random moves and fades to 5%. |

### The player AI

**What it sees:** 11 numbers per direction, plus 5 about the game. All values are between 0 and 1.

| Per direction | Meaning |
|---|---|
| open | 1 if there's no wall that way |
| fruit distance | shortest path to the nearest fruit going that way |
| gets closer to fruit | 1 if that move gets it closer |
| fruit nearby | how many fruit are within 8 steps that way |
| reverse | 1 if it's turning back the way it came |
| enemy distance | shortest path to the nearest enemy going that way |
| gets away | 1 if that move gets it farther from the nearest enemy |
| danger | how many enemies are within 3 steps that way |
| safe room | share of the maze it can reach before any enemy, going that way |
| safe fruit distance | nearest fruit it can reach before any enemy |
| been there | 1 if it visited that tile in the last 8 moves |

**Plus:** fruit left, level, distance to the nearest enemy, number of enemies, and hunger.

**Rewards**

| Event | Reward |
|---|---|
| Eat a fruit | +1 |
| Clear a level | +2 |
| Win (clear level 5) | +5 |
| Caught | −5 |
| Every move | −0.01 (be quick) |
| Step back onto a tile visited in the last 8 moves | −0.03 (don't dither) |
| Each move after 60 steps without eating | −0.03 (hunger) |
| Level drags on too long (training only) | −5 |

All distances come from a table of shortest paths between every pair of tiles. I compute it once with breadth-first search (BFS), and it includes the tunnels.

### The enemy coach (`enemy_team.py`)

- **Its choices:** 0 to 4 attackers (only up to the number of enemies in the game).
- **What it sees for each choice:** how many attack, what share of the team that is, whether it's "nobody" or "everybody", and whether the defenders would cover every fruit left.
- **What it sees about the game:**
  - team size, fruit left, and the level
  - how close the player is to fruit and to the enemies
  - how well the fruit the player wants is guarded
  - the player's safe room and how much fruit is near it
  - the last plan, and how long since the player ate
- **When it decides:** every 10 steps (about once a second), and again at every new level or life.
- **Team rewards:**

| Event | Reward |
|---|---|
| Catch the player | +5 |
| Player eats a fruit | −0.5 |
| Player clears a level | −2 |
| Player wins | −5 |
| Every step | −0.03 (no stalling) |

### How the pretrained AIs were trained

Training both sides at the same time is unstable, because each one keeps changing the other's world. So for the files in `pretrained/`, I trained in stages:

1. I trained the **coach** against a fixed, already-trained player AI, mixing difficulties and 1 to 4 enemies, for 3,000 games.
2. I **fine-tuned the player AI** against that fixed coach for 1,500 games, with the same mix of difficulties and enemy counts.
3. From each run, I kept the saved version that tested best.

The in-game training mode (`--train`) is the simpler version where both learn at once. It's great for watching the learning happen.

---

## Results

**Player AI vs the enemy team** (Medium, 3 lives, 20 games each):

| Enemies | Player AI wins | Turns straight back | Stand-offs |
|---|---|---|---|
| 1 | 95% | 12% | 0% |
| 2 | 70% | 8% | 0% |
| 3 | 30% | 8% | 0% |
| 4 | 30% | 11% | 0% |

**The coach uses every kind of plan** (share of plans chosen, Medium):

| Enemies | 0 attack (all defend) | 1 attack | 2 attack | 3 attack | 4 attack |
|---|---|---|---|---|---|
| 2 | 34% | 47% | 19% (all) | – | – |
| 3 | 31% | 15% | 33% | 21% (all) | – |
| 4 | 21% | 10% | 25% | 14% | 29% (all) |

**Problems I measured and fixed along the way:**

| Problem | Before | After |
|---|---|---|
| Single-player AI looping in test games (shared network fix) | 0–70% of test games won | 100% won |
| Player AI turning straight back (new inputs + revisit penalty) | 39–52% | about 10% |
| Stand-offs with 2+ enemies (guard spots + hunger + stand-off rule) | 20–65% of games | about 0% |
| Enemies frozen mid-trip on screen (glider) | 45% of frames | 0% |

---

## Training your own AIs

```bash
python main.py --train         # continues from models/ if it exists
python main.py --train --new   # starts from zero
```

- Press `+` until it says `MAX` to train fast, then `-` to slow down and watch what they learned.
- The bottom bar shows the player's win rate and the enemies' catch rate over the last 50 games, plus how much each AI is still exploring.
- **ESC** saves to `models/player.npz`, `models/coach.npz` and `training_log.csv` (one row per game).
- To play against your own trained AIs, copy the two `.npz` files from `models/` into `pretrained/`.

---

## Settings you can change

Everything is in `settings.py`:

| Setting | Default | What it does |
|---|---|---|
| `SCALE` | 3 | Window size. Use 2 on small screens. |
| `PLAYER_SPEED` | 9 | Tiles per second |
| `LIVES` | 3 | Set it to 1 for one-hit-and-done |
| `DIFFICULTIES` | see above | Enemy speed and mistake rate for Easy, Medium and Hard |
| `ENEMY_SLOWDOWN` | 0.07 | How much slower the enemies get for each extra enemy |
| `ENEMY_STARTS` | 4 spots | Where each enemy starts |
| `MAX_LEVEL`, `FIRST_LEVEL_FRUITS`, `EXTRA_FRUITS_PER_LEVEL` | 5, 5, 3 | Number of levels and fruit |

The rewards are at the top of `env.py` (player) and `enemy_team.py` (coach). The coach's timing (`DECIDE_EVERY`, `GUARD_DIST`, `FORCE_ATTACK_AFTER`) is also in `enemy_team.py`.

---

## What I learned

- **The inputs matter as much as the algorithm.** The biggest improvements came from giving the AI the right information (safe room, been there, hunger), not from tuning the network.
- **Rewards shape behavior in ways you don't expect.** The enemy learned to camp because time-outs were free, and the player learned to hide because hiding never got it caught. Fixing the rewards fixed the behavior.
- **Sharing one network across similar choices** (the four directions, or the coach's options) made learning faster and much more consistent.
- **Training two AIs against each other is an arms race.** They take turns getting ahead, so training in stages against a fixed opponent gave more reliable results.
- **Measure, don't guess.** I tracked back-and-forth rate, stand-offs and frozen frames to prove each fix worked.
- **Making the AI explainable** (the thinking panel) made it much easier to see why it did something dumb, and then fix it.

---

## Ideas for later

- A PyTorch version of `agent.py` to compare speed and results.
- Let each enemy learn its own movement again, on top of the coach's plan.
- A grid-image input with a convolutional network, so the AI learns from the whole maze instead of hand-made features.
- Power-ups that let the player chase the enemies for a few seconds.
- A learning-curve chart in training mode.
