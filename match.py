"""
Playing (not training): you or the trained player AI against 1-4 enemies.

The enemies never learn here. The ready-made coach AI (pretrained/coach.npz)
plans who attacks and who defends; DIFFICULTIES makes them slower or sloppier.
"""
import os

import pygame

from agent import DQNAgent
from enemy_team import EnemyTeam
from env import ChaseEnv
from settings import DIFFICULTIES, PRETRAINED_DIR, BASE_DIR, ENEMY_SLOWDOWN, LIVES
from thinking import explain_player, explain_team


def find_ai_file(name):
    """Look in the pretrained folder first, then right next to main.py."""
    for folder in (PRETRAINED_DIR, BASE_DIR):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return os.path.join(PRETRAINED_DIR, name)  # not found: this is where it should go


PRETRAINED_PLAYER = find_ai_file("player.npz")
PRETRAINED_COACH = find_ai_file("coach.npz")

# Arrow keys and WASD -> action number (0=LEFT 1=RIGHT 2=UP 3=DOWN)
KEY_ACTIONS = {
    pygame.K_LEFT: 0, pygame.K_a: 0,
    pygame.K_RIGHT: 1, pygame.K_d: 1,
    pygame.K_UP: 2, pygame.K_w: 2,
    pygame.K_DOWN: 3, pygame.K_s: 3,
}


class KeyboardPlayer:
    """
    Press a direction once and the player keeps going until it hits a wall.
    Press another direction early (like DOWN while going LEFT) and it remembers it:
    the moment there's an opening that way, it turns.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.moving = None   # the direction we're going right now
        self.wanted = None   # the last direction you pressed

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN and event.key in KEY_ACTIONS:
            self.wanted = KEY_ACTIONS[event.key]

    def choose(self, valid):
        """Called once per step. Returns an action, or None to stand still."""
        if self.wanted is not None and valid[self.wanted]:
            self.moving = self.wanted   # turn (or start, or turn around) as soon as that way is open
        if self.moving is not None and not valid[self.moving]:
            self.moving = None          # wall ahead: stop here
        return self.moving


class Match:
    def __init__(self, difficulty, human, n_enemies):
        settings = DIFFICULTIES[difficulty]
        self.difficulty, self.human = difficulty, human
        speed = settings["speed"] - ENEMY_SLOWDOWN * (n_enemies - 1)  # more enemies = each one slower
        self.env = ChaseEnv(n_enemies, enemy_speed=speed)
        self.team = EnemyTeam(DQNAgent.load(PRETRAINED_COACH), mistakes=settings["mistakes"])
        self.player_ai = None if human else DQNAgent.load(PRETRAINED_PLAYER)
        self.keyboard = KeyboardPlayer() if human else None
        self.learn = False
        self.games = 0
        self.results = {"win": 0, "caught": 0}
        self.new_game()

    def new_game(self):
        self.env.reset()
        self.lives = LIVES
        self._fresh_start()

    def _fresh_start(self):
        """New game, level or life: the coach makes a new plan, the keyboard forgets old presses."""
        self.team.reset()
        self.team.make_plan(self.env)
        if self.keyboard:
            self.keyboard.reset()

    def handle_event(self, event):
        if self.keyboard:
            self.keyboard.handle_event(event)

    def step(self):
        """Advance one tile. Returns (event, done)."""
        env = self.env
        if self.keyboard:
            p_action = self.keyboard.choose(env.player_valid())
        else:
            # A tiny bit of randomness so the AI can never get stuck going back and forth
            p_action = self.player_ai.act(env.player_features(), env.player_valid(), 0.02)

        if self.team.needs_plan():
            self.team.make_plan(env)   # about once a second: who attacks, who defends
        e_actions = self.team.moves(env) if env.enemies_move_now() else None

        _, _, done, event = env.step(p_action, e_actions)
        self.team.tick()
        if event == "level":
            self._fresh_start()
        if done and env.result == "caught" and self.lives > 1:
            self.lives -= 1           # lose a life: everyone back to their spots, keep playing
            env.respawn()
            self._fresh_start()
            return "life", False
        if done:
            self.lives = 0
            self.games += 1
            self.results[env.result] += 1
        return event, done

    # ---------- What's on screen ----------
    def thinking(self):
        return {"player": None if self.human else explain_player(self.env, self.player_ai),
                "team": explain_team(self.env, self.team)}

    def end_message(self, result):
        if result == "caught":
            return "GAME OVER"
        return "YOU WIN!" if self.human else "PLAYER AI WINS!"

    def status_lines(self, speed_text, paused):
        who = "YOU" if self.human else "PLAYER AI"
        n = self.env.n_enemies
        controls = ("arrows / WASD to move" if self.human
                    else ("PAUSED   P = resume" if paused else f"speed {speed_text}   +/-   P pause"))
        return [
            (f"{who}  vs  {n} {'ENEMY' if n == 1 else 'ENEMIES'} ({self.difficulty})", "ESC = menu", None),
            (f"won {self.results['win']}   caught {self.results['caught']}", "this session", "player"),
            (controls, "", None),
        ]
