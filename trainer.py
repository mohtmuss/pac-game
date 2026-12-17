"""
Training mode: the player AI and the enemy coach AI learn while they play each other.

  - The player AI picks a move every step.
  - The enemy coach picks a plan about once a second (how many ATTACK, how many
    DEFEND); path-finding then moves each enemy toward its job.
Both store what happened and learn a little from their memories as they go.
"""
import csv
import os
import random
from collections import deque

import numpy as np

from agent import DQNAgent
from enemy_team import EnemyTeam, COACH_PER_ACTION, COACH_GLOBAL, COACH_ACTIONS, coach_reward
from env import ChaseEnv, P_PER_ACTION, P_GLOBAL
from settings import BASE_DIR, MAX_ENEMIES
from thinking import explain_player, explain_team

MODEL_DIR = os.path.join(BASE_DIR, "models")
PLAYER_MODEL = os.path.join(MODEL_DIR, "player.npz")
COACH_MODEL = os.path.join(MODEL_DIR, "coach.npz")
LOG_PATH = os.path.join(BASE_DIR, "training_log.csv")

EPS_END = 0.05
PLAYER_EPS_DECAY = 40_000   # player: exploration fades over this many moves
COACH_EPS_DECAY = 4_000     # coach: ...over this many plans
WARMUP_MOVES = 1_000        # collect some experience before the player learns
STEP_LIMIT = 800            # training only: end a level that drags on this long
SAVE_EVERY = 25             # games
STATS_WINDOW = 50           # stats are over the last this-many games


class Trainer:
    def __init__(self, seed=0, resume=False, learn=True, n_enemies=None):
        """n_enemies: None = a random number (1 to MAX_ENEMIES) each game."""
        self.env = ChaseEnv(seed=seed, step_limit=STEP_LIMIT)
        self.rng = random.Random(seed)
        self.fixed_enemies = n_enemies
        self.learn = learn
        if resume or not learn:
            self.player = DQNAgent.load(PLAYER_MODEL)
            self.coach = DQNAgent.load(COACH_MODEL)
        else:
            self.player = DQNAgent(P_PER_ACTION, P_GLOBAL, seed=seed)
            self.coach = DQNAgent(COACH_PER_ACTION, COACH_GLOBAL, n_actions=COACH_ACTIONS,
                                  seed=seed + 1, target_sync=500)
        self.team = EnemyTeam(self.coach, seed=seed)

        # Resuming keeps a little exploration, starting fresh explores a lot
        self.player_moves = PLAYER_EPS_DECAY if resume else 0
        self.coach_plans = COACH_EPS_DECAY if resume else 0
        self.games = 0
        self.recent = deque(maxlen=STATS_WINDOW)  # (result, fruit) of recent games
        self.log = []
        if resume and os.path.exists(LOG_PATH):  # keep counting from last time
            with open(LOG_PATH) as f:
                self.log = list(csv.DictReader(f))
            self.games = len(self.log)
            for row in self.log[-STATS_WINDOW:]:
                self.recent.append((row["result"], int(row["fruit"])))
        self.new_game()

    # ---------- Exploration ----------
    def _epsilon(self, count, decay):
        if not self.learn:
            return 0.0
        return max(EPS_END, 1.0 - (1.0 - EPS_END) * count / decay)

    @property
    def player_epsilon(self):
        return self._epsilon(self.player_moves, PLAYER_EPS_DECAY)

    @property
    def coach_epsilon(self):
        return self._epsilon(self.coach_plans, COACH_EPS_DECAY)

    # ---------- One game ----------
    def new_game(self):
        n = self.fixed_enemies or self.rng.randint(1, MAX_ENEMIES)
        self.env.reset(n)
        self.team.reset()
        self.p_pending = None   # the player's last (state, action, reward so far)
        self.c_pending = None   # the coach's last (state, plan, reward so far)

    def step(self):
        """Advance one tile. Returns (event, done)."""
        env, team = self.env, self.team

        # The coach makes a new plan about once a second
        if team.needs_plan():
            c_state, c_valid, plan = team.make_plan(env, self.coach_epsilon)
            if self.c_pending and self.learn:
                self.coach.remember(*self.c_pending, c_state, False, c_valid)
                self.coach.learn()
            self.c_pending = [c_state, plan, 0.0]
            self.coach_plans += 1

        # The player picks a move every step
        p_state, p_valid = env.player_features(), env.player_valid()
        if self.p_pending and self.learn:
            self.player.remember(*self.p_pending, p_state, False, p_valid)
            if self.player_moves >= WARMUP_MOVES:
                self.player.learn()
        p_action = self.player.act(p_state, p_valid, self.player_epsilon)
        self.player_moves += 1

        e_actions = team.moves(env) if env.enemies_move_now() else None
        p_reward, _, done, event = env.step(p_action, e_actions)
        team.tick()
        self.p_pending = (p_state, p_action, p_reward)
        self.c_pending[2] += coach_reward(event)
        if event == "level":
            team.reset()  # new level: new plan right away

        if done:
            self._finish_game()
        return event, done

    def _finish_game(self):
        env = self.env
        if self.learn:  # each AI's last decision leads to the end of the game
            ended = env.result != "stuck"  # a cut-off game isn't a real ending
            self.player.remember(*self.p_pending, np.zeros_like(self.p_pending[0]), ended,
                                 np.ones(4, dtype=bool))
            self.coach.remember(*self.c_pending, np.zeros_like(self.c_pending[0]), ended,
                                np.ones(COACH_ACTIONS, dtype=bool))
            self.coach.learn()

        self.games += 1
        self.recent.append((env.result, env.score))
        self.log.append({"game": self.games, "enemies": env.n_enemies, "result": env.result,
                         "fruit": env.score, "level": env.level,
                         "player_explore": round(self.player_epsilon, 3),
                         "coach_explore": round(self.coach_epsilon, 3)})
        if self.learn and self.games % SAVE_EVERY == 0:
            self.save()

    # ---------- Stats & saving ----------
    def stats(self):
        n = len(self.recent)
        if n == 0:
            return {"games": 0, "win": 0, "caught": 0, "stuck": 0, "fruit": 0}
        count = lambda r: sum(1 for res, _ in self.recent if res == r) / n
        return {"games": n, "win": count("win"), "caught": count("caught"),
                "stuck": count("stuck"), "fruit": float(np.mean([f for _, f in self.recent]))}

    def save(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.player.save(PLAYER_MODEL)
        self.coach.save(COACH_MODEL)
        if self.log:
            with open(LOG_PATH, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.log[0].keys()))
                writer.writeheader()
                writer.writerows(self.log)

    # ---------- What's on screen ----------
    def thinking(self):
        return {"player": explain_player(self.env, self.player), "team": explain_team(self.env, self.team)}

    def handle_event(self, event):
        pass  # nobody to control: both sides are AIs

    def end_message(self, result):
        return {"caught": "CAUGHT!", "win": "PLAYER WINS!", "stuck": "TOO LONG - NEXT GAME"}[result]

    def status_lines(self, speed_text, paused):
        s = self.stats()
        recent = f"   (last {s['games']})" if s["games"] else ""
        right = "PAUSED   P = resume" if paused else f"speed {speed_text}   +/-   P pause"
        return [
            (f"TRAINING  GAME {self.games + 1}   ({self.env.n_enemies} enemies)", right, None),
            (f"PLAYER   wins {s['win']:.0%}   avg fruit {s['fruit']:.1f}{recent}",
             f"exploring {self.player_epsilon:.0%}", "player"),
            (f"ENEMIES  catch {s['caught']:.0%}   stand-offs {s['stuck']:.0%}{recent}",
             f"coach exploring {self.coach_epsilon:.0%}", "enemy"),
        ]
