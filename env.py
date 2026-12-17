"""
The game rules: a player collecting fruit, and 1-4 enemies trying to catch it.

Everything moves one whole tile per step. The window (main.py) draws these
same steps. There's no timer: a level ends when all its fruit is eaten, and
the game ends when every level is cleared or an enemy catches the player.

    env = ChaseEnv(n_enemies=3)
    env.reset()
    player_reward, enemy_rewards, done, event = env.step(player_action, enemy_actions)
    # actions: 0=LEFT 1=RIGHT 2=UP 3=DOWN, or None to stay put.
    # enemy_actions is a list (one per enemy, None = stay), or None on steps the enemies don't move.
"""
import random
from collections import deque

import numpy as np

from maze import LAYOUT
from settings import (COLS, ROWS, MAX_LEVEL, FIRST_LEVEL_FRUITS, EXTRA_FRUITS_PER_LEVEL,
                      ENEMY_STARTS, MAX_ENEMIES, ENEMY_SPEED)

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # LEFT, RIGHT, UP, DOWN
OPPOSITE = [1, 0, 3, 2]

# ---------- Rewards ----------
# Player: eat fruit, clear levels, don't get caught (every move costs a little, so be quick).
# Stepping back onto a tile it just left costs a bit extra, so it doesn't dither back and forth.
P_FRUIT, P_STEP, P_LEVEL, P_WIN, P_CAUGHT = 1.0, -0.01, 2.0, 5.0, -5.0
P_REVISIT = -0.03
# Getting hungry: after HUNGRY_AFTER steps without eating, every step costs extra.
# Stops the player AI from just hiding when the fruit is guarded.
P_HUNGRY, HUNGRY_AFTER = -0.03, 60
P_STALLED = -5.0   # training only: a level that drags on too long counts as badly as being caught
# Enemies (a team): any enemy catching the player is a win for all of them.
# Each one also gets a little reward for closing in, and a small penalty for
# sitting on a teammate, so they spread out instead of walking in a line.
E_CATCH, E_STEP, E_PLAYER_LEVEL, E_PLAYER_WIN = 5.0, -0.01, -1.0, -3.0
E_CLOSE_IN, E_CROWD = 0.1, -0.05

NEARBY = 8   # "fruit nearby" = reachable within this many steps
DANGER = 3   # an enemy is "dangerous" within this many steps
MEMORY = 8   # the player remembers its last this-many tiles (to notice going back and forth)

# What each AI sees (see player_features / enemy_features)
P_PER_ACTION, P_GLOBAL = 11, 5
E_PER_ACTION, E_GLOBAL = 7, 4


def fruits_for_level(level):
    return FIRST_LEVEL_FRUITS + (level - 1) * EXTRA_FRUITS_PER_LEVEL


class MazeGraph:
    """The maze as a graph of open tiles, with every tile-to-tile distance precomputed."""

    def __init__(self):
        self.tiles = [(c, r) for r in range(ROWS) for c in range(COLS) if LAYOUT[r][c] != "#"]
        self.index = {tile: i for i, tile in enumerate(self.tiles)}
        n = len(self.tiles)

        # moves[i, a] = the tile you reach by doing action a from tile i (-1 = wall)
        self.moves = np.full((n, 4), -1, dtype=np.int64)
        for i, (c, r) in enumerate(self.tiles):
            for a, (dx, dy) in enumerate(ACTIONS):
                target = ((c + dx) % COLS, (r + dy) % ROWS)  # % = side tunnels
                self.moves[i, a] = self.index.get(target, -1)

        # dist[i, j] = shortest number of moves from tile i to tile j
        self.dist = np.stack([self._bfs(i) for i in range(n)])
        self.max_dist = float(self.dist.max())

        start = next((c, r) for r, line in enumerate(LAYOUT) for c, ch in enumerate(line) if ch == "P")
        self.player_start = self.index[start]
        self.enemy_starts = [self.index[tile] for tile in ENEMY_STARTS]

    def _bfs(self, start):
        dist = np.full(len(self.tiles), -1, dtype=np.int64)
        dist[start] = 0
        queue = deque([start])
        while queue:
            i = queue.popleft()
            for j in self.moves[i]:
                if j >= 0 and dist[j] < 0:
                    dist[j] = dist[i] + 1
                    queue.append(j)
        return dist

    def valid_actions(self, pos):
        return self.moves[pos] >= 0  # True where there's no wall


class ChaseEnv:
    def __init__(self, n_enemies=1, seed=None, enemy_speed=ENEMY_SPEED, step_limit=None):
        """
        step_limit: only for training. Ends a level that drags on this many steps
        (e.g. a beginner AI wandering forever). Real games have no limit.
        """
        self.graph = MazeGraph()
        self.rng = random.Random(seed)
        self.n_enemies = n_enemies
        self.enemy_speed = enemy_speed
        self.step_limit = step_limit

    # ---------- Game flow ----------
    def reset(self, n_enemies=None):
        if n_enemies is not None:
            self.n_enemies = n_enemies
        self.level = 1
        self.score = 0           # fruit eaten this game
        self.result = None       # "win" or "caught" when the game ends ("stuck" if step_limit hit)
        self.player = self.graph.player_start
        self.player_prev_action = None
        self.recent = deque(maxlen=MEMORY)
        self._start_level()

    def _start_level(self):
        # Enemies go back to their own start spots every level
        self.enemies = list(self.graph.enemy_starts[:self.n_enemies])
        self.enemy_prev_actions = [None] * self.n_enemies
        self.enemy_energy = 0.0
        self.level_steps = 0
        self.since_fruit = 0     # steps since the player last ate (a stand-off if it grows)
        blocked = {self.player, *self.enemies}
        choices = [i for i in range(len(self.graph.tiles)) if i not in blocked]
        self.fruits = set(self.rng.sample(choices, fruits_for_level(self.level)))

    def respawn(self):
        """After losing a life: everyone goes back to their start spots. Eaten fruit stays eaten."""
        self.player = self.graph.player_start
        self.player_prev_action = None
        self.recent.clear()
        self.enemies = list(self.graph.enemy_starts[:self.n_enemies])
        self.enemy_prev_actions = [None] * self.n_enemies
        self.enemy_energy = 0.0
        self.result = None

    def enemies_move_now(self):
        """Enemies are slower than the player: they skip some steps."""
        self.enemy_energy += self.enemy_speed
        if self.enemy_energy >= 1:
            self.enemy_energy -= 1
            return True
        return False

    def step(self, player_action, enemy_actions=None):
        g = self.graph
        old_player, old_enemies = self.player, list(self.enemies)
        gaps_before = [g.dist[e, self.player] for e in self.enemies]

        if player_action is not None:
            self.recent.append(self.player)
            self.player = int(g.moves[self.player, player_action])
            self.player_prev_action = player_action
        if enemy_actions is not None:
            for i, a in enumerate(enemy_actions):
                if a is None:
                    continue  # this enemy stays put (e.g. guarding a fruit)
                self.enemies[i] = int(g.moves[self.enemies[i], a])
                self.enemy_prev_actions[i] = a
        self.level_steps += 1
        self.since_fruit += 1

        p_reward = P_STEP
        if player_action is not None and self.player in self.recent:
            p_reward += P_REVISIT
        if self.since_fruit > HUNGRY_AFTER:
            p_reward += P_HUNGRY
        e_rewards = [E_STEP] * self.n_enemies

        # Caught: on the same tile as an enemy, or walked through one
        for old_e, e in zip(old_enemies, self.enemies):
            if self.player == e or (self.player == old_e and e == old_player):
                self.result = "caught"
                return p_reward + P_CAUGHT, [r + E_CATCH for r in e_rewards], True, "caught"

        event = None
        if self.player in self.fruits:
            self.fruits.remove(self.player)
            self.score += 1
            self.since_fruit = 0
            p_reward += P_FRUIT
            event = "fruit"

        if not self.fruits:
            if self.level == MAX_LEVEL:
                self.result = "win"
                return p_reward + P_WIN, [r + E_PLAYER_WIN for r in e_rewards], True, "win"
            self.level += 1
            self._start_level()
            return p_reward + P_LEVEL, [r + E_PLAYER_LEVEL for r in e_rewards], False, "level"

        for i, e in enumerate(self.enemies):
            e_rewards[i] += E_CLOSE_IN * (gaps_before[i] - g.dist[e, self.player])
            if self.enemies.count(e) > 1:
                e_rewards[i] += E_CROWD

        if self.step_limit and self.level_steps >= self.step_limit:
            self.result = "stuck"
            return p_reward + P_STALLED, e_rewards, True, "stuck"
        return p_reward, e_rewards, False, event

    # ---------- What each AI sees ----------
    def player_features(self):
        """
        For each direction (LEFT, RIGHT, UP, DOWN), 11 numbers:
          open, fruit distance, gets closer to fruit, fruit nearby, reverse,
          nearest-enemy distance, gets away from the nearest enemy,
          danger (how many enemies are very close that way),
          safe room (how much of the maze you can reach before any enemy can, going that way),
          safe fruit distance (nearest fruit you'd reach before any enemy),
          been there (that tile was visited in the last few moves: a sign of going back and forth)
        Plus 5: fruit left, level, how far the nearest enemy is, how many enemies,
        and how hungry it is (steps since it last ate).
        """
        g, f = self.graph, np.zeros(4 * P_PER_ACTION + P_GLOBAL, dtype=np.float32)
        fruits = np.fromiter(self.fruits, dtype=np.int64)
        enemies = np.array(self.enemies, dtype=np.int64)
        fruit_here = g.dist[self.player, fruits].min()
        enemy_here = g.dist[self.player, enemies].min()
        enemy_reach = g.dist[enemies].min(axis=0)  # for every tile: how soon the nearest enemy gets there
        n_tiles = len(g.tiles)

        for a in range(4):
            nxt, base = g.moves[self.player, a], a * P_PER_ACTION
            if nxt < 0:
                f[base + 1] = f[base + 9] = 1.0  # a wall counts as "fruit is as far as possible"
                continue
            d = g.dist[nxt, fruits]
            e = g.dist[nxt, enemies]
            mine = g.dist[nxt] + 1 < enemy_reach    # tiles I'd reach first going this way
            safe_fruit = d[mine[fruits]]
            f[base + 0] = 1.0
            f[base + 1] = d.min() / g.max_dist
            f[base + 2] = float(d.min() < fruit_here)
            f[base + 3] = min(int((d <= NEARBY).sum()), 5) / 5
            f[base + 4] = float(self.player_prev_action is not None and a == OPPOSITE[self.player_prev_action])
            f[base + 5] = e.min() / g.max_dist
            f[base + 6] = float(e.min() > enemy_here)
            f[base + 7] = min(int((e <= DANGER).sum()), 2) / 2
            f[base + 8] = mine.sum() / n_tiles
            f[base + 9] = safe_fruit.min() / g.max_dist if len(safe_fruit) else 1.0
            f[base + 10] = float(nxt in self.recent)

        f[-5] = len(fruits) / fruits_for_level(self.level)
        f[-4] = self.level / MAX_LEVEL
        f[-3] = enemy_here / g.max_dist
        f[-2] = self.n_enemies / MAX_ENEMIES
        f[-1] = min(self.since_fruit / (2 * HUNGRY_AFTER), 1.0)
        return f

    def enemy_features(self, i):
        """
        What enemy number i sees. For each direction, 7 numbers:
          open, player distance, gets closer to player, reverse,
          distance to the fruit the player is closest to, gets closer to that fruit,
          distance to the nearest teammate
        Plus 4: fruit left, level, how far the player is, and
        whether this enemy is the closest one to the player (so the others can cut it off).
        """
        g, f = self.graph, np.zeros(4 * E_PER_ACTION + E_GLOBAL, dtype=np.float32)
        me = self.enemies[i]
        mates = np.array([e for j, e in enumerate(self.enemies) if j != i], dtype=np.int64)
        fruits = np.fromiter(self.fruits, dtype=np.int64)
        target = fruits[np.argmin(g.dist[self.player, fruits])]  # where the player is likely going
        player_here = g.dist[me, self.player]
        target_here = g.dist[me, target]

        for a in range(4):
            nxt, base = g.moves[me, a], a * E_PER_ACTION
            if nxt < 0:
                f[base + 1] = f[base + 4] = 1.0
                continue
            p = g.dist[nxt, self.player]
            t = g.dist[nxt, target]
            f[base + 0] = 1.0
            f[base + 1] = p / g.max_dist
            f[base + 2] = float(p < player_here)
            f[base + 3] = float(self.enemy_prev_actions[i] is not None and a == OPPOSITE[self.enemy_prev_actions[i]])
            f[base + 4] = t / g.max_dist
            f[base + 5] = float(t < target_here)
            f[base + 6] = g.dist[nxt, mates].min() / g.max_dist if len(mates) else 1.0

        closest = min(g.dist[e, self.player] for e in self.enemies)
        f[-4] = len(fruits) / fruits_for_level(self.level)
        f[-3] = self.level / MAX_LEVEL
        f[-2] = player_here / g.max_dist
        f[-1] = float(player_here == closest)
        return f

    def player_valid(self):
        return self.graph.valid_actions(self.player)

    def enemy_valid(self, i):
        return self.graph.valid_actions(self.enemies[i])

    def tile(self, index):
        return self.graph.tiles[index]
