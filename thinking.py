"""
Turns the AIs' numbers into something you can watch: what the player AI is
thinking (how good each direction looks, and why) and what the enemy team's plan is.
"""
import numpy as np

from env import P_PER_ACTION

DIRECTION_NAMES = ["LEFT", "RIGHT", "UP", "DOWN"]


def path(graph, start, goal, limit=40):
    """The tiles along a shortest path from start to goal (for drawing dotted lines)."""
    tiles, pos = [], start
    for _ in range(limit):
        if pos == goal:
            break
        options = [graph.moves[pos, a] for a in range(4) if graph.moves[pos, a] >= 0]
        pos = int(min(options, key=lambda t: graph.dist[t, goal]))
        tiles.append(pos)
    return tiles


def explain_player(env, agent):
    """What the player AI would do right now, and why."""
    g = env.graph
    feats = env.player_features()
    valid = env.player_valid()
    q = agent.q_values(feats[None])[0].astype(float)
    q[~valid] = np.nan
    best = int(np.nanargmax(q))

    # Read back the numbers it saw for the direction it likes best
    f = feats[best * P_PER_ACTION:(best + 1) * P_PER_ACTION]
    fruit_steps = round(f[1] * g.max_dist)
    enemy_now = round(feats[-3] * g.max_dist)
    hungry = feats[-1] >= 0.5
    enemy_that_way = round(f[5] * g.max_dist)
    gets_closer, gets_away, safe_room = f[2] > 0.5, f[6] > 0.5, f[8]

    if enemy_now <= 4 and gets_away:
        intent, mood = "ESCAPING", "danger"
    elif gets_closer and f[9] < 1.0:
        intent, mood = "GOING FOR FRUIT", "good"
    elif gets_closer:
        intent, mood = "RISKY FRUIT RUN", "danger"
    else:
        intent, mood = "FINDING A SAFE WAY", "wait"

    reasons = [
        f"fruit {fruit_steps} steps that way" + (" (getting closer)" if gets_closer else ""),
        f"nearest enemy {enemy_now} steps" + (" - moving away" if gets_away else
                                              f" ({enemy_that_way} that way)"),
        f"safe room that way: {safe_room:.0%} of the maze",
    ]
    if hungry:
        reasons.append("hungry: no fruit lately, takes more risks")

    # The fruit it's heading for: nearest one it can reach before any enemy (else nearest)
    nxt = int(g.moves[env.player, best])
    fruits = np.fromiter(env.fruits, dtype=np.int64)
    enemies = np.array(env.enemies, dtype=np.int64)
    safe = fruits[g.dist[nxt, fruits] + 1 < g.dist[enemies][:, fruits].min(axis=0)]
    pool = safe if len(safe) else fruits
    goal = int(pool[np.argmin(g.dist[nxt, pool])])
    return {"q": q, "best": best, "intent": intent, "mood": mood, "reasons": reasons,
            "path": [nxt] + path(g, nxt, goal), "goal": goal}


def explain_team(env, team):
    """The enemy team's current plan, each enemy's job, and the options the coach weighed."""
    g = env.graph
    jobs, paths = [], []
    for i in range(env.n_enemies):
        role = team.roles[i] if i < len(team.roles) else "DEFEND"
        target = team.targets[i] if i < len(team.targets) and team.targets[i] is not None else env.player
        guarded = team.guarding[i] if i < len(team.guarding) else None
        job = team.jobs[i] if i < len(team.jobs) and team.jobs[i] else "getting ready"
        jobs.append((role, job))
        paths.append((role, path(g, env.enemies[i], target, limit=25), guarded if guarded is not None else target))
    k = team.attackers or 0
    return {"attackers": k, "defenders": env.n_enemies - k, "jobs": jobs, "paths": paths,
            "coach_q": team.coach_q, "n": env.n_enemies, "forced": team.forced,
            "next_plan": max(team.timer, 0)}
