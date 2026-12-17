"""
The enemy team: a coach AI makes the plan, path-finding moves each enemy.

About once a second (every DECIDE_EVERY steps) the coach picks how many enemies
ATTACK. The rest DEFEND. With 4 enemies it can choose 0, 1, 2, 3 or 4 attackers.

  ATTACK  the enemies closest to the player. The first one chases the player
          directly, the second cuts it off a few tiles ahead (on its way to the
          fruit it wants), the third chases, the fourth cuts off...
  DEFEND  each defender guards a different fruit, starting with the fruits
          closest to the player. It stands GUARD_DIST tiles out from the fruit,
          between the fruit and the player, and strikes if the player gets close.

The coach is a DQN like the others. It learns which plan works best in each
situation from the team's rewards: catching the player is great, letting it eat
fruit or clear a level is bad, and every step costs a little (so no stalling).
"""
import random

import numpy as np

from env import fruits_for_level
from settings import MAX_ENEMIES, MAX_LEVEL

DECIDE_EVERY = 10      # steps between plans (about 1 second at normal speed)
AHEAD = 4              # how far ahead of the player the "cut off" attacker aims
GUARD_DIST = 2         # defenders stand this many tiles out from their fruit, toward the player

# Team rewards for the coach
STEP_REWARD = -0.03
EVENT_REWARD = {"caught": 5.0, "fruit": -0.5, "level": -2.0, "win": -5.0}

# The coach's choices: 0..MAX_ENEMIES attackers
COACH_ACTIONS = MAX_ENEMIES + 1
COACH_PER_ACTION, COACH_GLOBAL = 5, 11
STANDOFF = 150         # steps without the player eating that count as a full stand-off
FORCE_ATTACK_AFTER = 100   # game rule: after this many steps (~11 s) without the player eating,
                           # at least half the team must attack, so the game never freezes


class EnemyTeam:
    def __init__(self, coach, mistakes=0.0, seed=None):
        self.coach = coach          # a DQNAgent with COACH_ACTIONS actions
        self.mistakes = mistakes    # chance of a random move instead of the planned one
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        """New game, level or life: make a new plan right away."""
        self.attackers = None       # number of attackers in the current plan
        self.timer = 0
        self.roles = []             # "ATTACK" / "DEFEND" for each enemy
        self.targets = []           # tile each enemy is heading for
        self.guarding = []          # the fruit each defender guards (None for attackers)
        self.jobs = []              # what each enemy is doing, for the screen
        self.coach_q = None         # how good the coach thought each option was
        self.forced = False         # True when the stand-off rule overrode the coach

    # ---------- The coach's decision ----------
    def features(self, env):
        """
        What the coach sees. For each option (0..4 attackers): how many attack,
        what fraction of the team that is, "nobody attacks", "everybody attacks",
        and whether the defenders would cover every fruit left (= nothing to eat).
        Plus 11 numbers about the game: team size, fruit left, how close the player
        is to fruit and to the enemies, how well the fruit it wants is guarded,
        how much safe room the player has, fruit near the player, level, last plan,
        and how long since the player last ate (a stand-off is building up).
        """
        g, n = env.graph, env.n_enemies
        f = np.zeros(COACH_ACTIONS * COACH_PER_ACTION + COACH_GLOBAL, dtype=np.float32)
        for k in range(COACH_ACTIONS):
            base = k * COACH_PER_ACTION
            f[base:base + 5] = [k / MAX_ENEMIES, min(k / n, 1.0), float(k == 0), float(k == n),
                                float(n - k >= len(env.fruits))]

        fruits = np.fromiter(env.fruits, dtype=np.int64)
        enemies = np.array(env.enemies, dtype=np.int64)
        player_to_fruit = g.dist[env.player, fruits]
        wanted = fruits[np.argmin(player_to_fruit)]
        enemy_to_player = g.dist[enemies, env.player]
        safe_room = (g.dist[env.player] < g.dist[enemies].min(axis=0)).sum() / len(g.tiles)
        m = g.max_dist
        f[-11:] = [n / MAX_ENEMIES, len(fruits) / fruits_for_level(env.level),
                   player_to_fruit.min() / m, enemy_to_player.min() / m, enemy_to_player.mean() / m,
                   g.dist[enemies, wanted].min() / m, safe_room,
                   min(int((player_to_fruit <= 8).sum()), 5) / 5, env.level / MAX_LEVEL,
                   (self.attackers or 0) / MAX_ENEMIES, min(env.since_fruit / STANDOFF, 1.0)]
        return f

    def valid(self, env):
        mask = np.zeros(COACH_ACTIONS, dtype=bool)
        mask[:env.n_enemies + 1] = True
        return mask

    def needs_plan(self):
        return self.attackers is None or self.timer <= 0

    def make_plan(self, env, epsilon=0.0):
        """The coach picks how many attack. Returns (state, valid, choice) for learning."""
        state, valid = self.features(env), self.valid(env)
        q = self.coach.q_values(state[None])[0].astype(float)
        q[~valid] = np.nan
        self.coach_q = q
        self.attackers = self.coach.act(state, valid, epsilon)
        self.forced = False
        at_least = -(-env.n_enemies // 2)  # half the team, rounded up
        if env.since_fruit >= FORCE_ATTACK_AFTER and self.attackers < at_least:
            self.attackers, self.forced = at_least, True
        self.timer = DECIDE_EVERY
        # The enemies closest to the player become the attackers
        order = sorted(range(env.n_enemies), key=lambda i: env.graph.dist[env.enemies[i], env.player])
        self.roles = ["DEFEND"] * env.n_enemies
        for i in order[:self.attackers]:
            self.roles[i] = "ATTACK"
        self.update_targets(env)  # give everyone their new job right away
        return state, valid, self.attackers

    def tick(self):
        self.timer -= 1

    # ---------- Moving ----------
    def _step_toward(self, g, pos, target):
        if pos == target:
            return None  # already there: stay
        options = [a for a in range(4) if g.moves[pos, a] >= 0]
        best = min(g.dist[g.moves[pos, a], target] for a in options)
        return self.rng.choice([a for a in options if g.dist[g.moves[pos, a], target] == best])

    def _ahead_of_player(self, env, fruit):
        """The tile AHEAD steps along the player's shortest path to the fruit it wants."""
        g, pos = env.graph, env.player
        for _ in range(AHEAD):
            if pos == fruit:
                break
            pos = g.moves[pos, self._step_toward(g, pos, fruit)]
        return int(pos)

    def update_targets(self, env):
        g = env.graph
        fruits = sorted(env.fruits, key=lambda f: g.dist[env.player, f])
        self.targets = [None] * env.n_enemies
        self.guarding = [None] * env.n_enemies
        self.jobs = [""] * env.n_enemies

        attackers = sorted((i for i, r in enumerate(self.roles) if r == "ATTACK"),
                           key=lambda i: g.dist[env.enemies[i], env.player])
        ahead = self._ahead_of_player(env, fruits[0])
        for j, i in enumerate(attackers):
            chase = j % 2 == 0  # chase, cut off, chase, cut off
            self.targets[i] = env.player if chase else ahead
            self.jobs[i] = "chasing you" if chase else "cutting you off"

        # Each defender takes the closest free fruit to the player
        defenders = [i for i, r in enumerate(self.roles) if r == "DEFEND"]
        for fruit in fruits:
            if not defenders:
                break
            i = min(defenders, key=lambda d: g.dist[env.enemies[d], fruit])
            self.guarding[i] = fruit
            defenders.remove(i)
        for i in defenders:  # more defenders than fruit: all guard the closest one
            self.guarding[i] = fruits[0]
        for i, fruit in enumerate(self.guarding):
            if fruit is not None:
                self.targets[i] = self._guard_spot(env, fruit)
                self.jobs[i] = "blocking you!" if self.targets[i] == env.player else "guarding fruit"

    def _guard_spot(self, env, fruit):
        """Where a defender stands: GUARD_DIST tiles out from the fruit, toward the player.
        If the player is already that close to the fruit, go for the player."""
        g = env.graph
        if g.dist[env.player, fruit] <= GUARD_DIST + 1:
            return env.player
        pos = fruit
        for _ in range(GUARD_DIST):
            pos = int(g.moves[pos, self._step_toward(g, pos, env.player)])
        return pos

    def moves(self, env):
        """One move for every enemy (None = stay where it is)."""
        g = env.graph
        self.update_targets(env)
        actions = []
        for i, pos in enumerate(env.enemies):
            if self.rng.random() < self.mistakes:
                actions.append(self.rng.choice([a for a in range(4) if g.moves[pos, a] >= 0]))
            else:
                actions.append(self._step_toward(g, pos, self.targets[i]))
        return actions


def coach_reward(event):
    return STEP_REWARD + EVENT_REWARD.get(event, 0.0)
