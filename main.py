"""
The maze game: you or an AI, against a trained enemy AI.

    python main.py                 # menu: pick YOU or AI, difficulty, and 1-4 enemies
    python main.py --train         # watch both AIs learn against each other
    python main.py --train --new   # ...starting from zero instead of your saved training

In a game:      ESC = back to the menu,  V = hide/show the thinking arrows on the maze
Watching AIs:   + / - = speed,  P = pause
"""
import argparse
import os
import time

import pygame

from env import COLS, ROWS
from match import Match, KEY_ACTIONS, PRETRAINED_PLAYER, PRETRAINED_COACH
from settings import (WINDOW_WIDTH, WINDOW_HEIGHT, FPS, TILE_SIZE, PLAYER_SPEED, WIDTH,
                      DIFFICULTIES, PRETRAINED_DIR, BASE_DIR, MAX_ENEMIES)
from trainer import Trainer, PLAYER_MODEL, COACH_MODEL
from view import View, STATUS_HEIGHT, PANEL_WIDTH

SPEEDS = [1, 2, 4, 8, 16, 64, None]   # x normal game speed; None = as fast as possible
READY_TIME = 1.5                       # seconds of "GET READY" before you play
FOREVER = float("inf")
ENTER_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)


def tile_center(tile):
    col, row = tile
    return (col + 0.5) * TILE_SIZE, (row + 0.5) * TILE_SIZE


def between(a, b, t):
    """Pixel position t of the way from tile a to tile b (handles the side tunnels)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx > COLS / 2: dx -= COLS
    if dx < -COLS / 2: dx += COLS
    if dy > ROWS / 2: dy -= ROWS
    if dy < -ROWS / 2: dy += ROWS
    x, y = tile_center(a)
    return (x + dx * t * TILE_SIZE) % WIDTH, y + dy * t * TILE_SIZE


def wrapped(d, size):
    """Shortest way around for the side tunnels: -1 instead of +27, etc."""
    if d > size / 2:
        return d - size
    if d < -size / 2:
        return d + size
    return d


class Glider:
    """
    Draws an enemy sliding smoothly at a steady speed. Enemies are slower than
    the player, so in the game they move on some steps and wait on others;
    drawn tile by tile that looks like stop-and-go. The glider keeps a short
    list of tiles to visit and moves through them at the enemy's average speed.
    """

    def __init__(self, tile):
        self.snap(tile)

    def snap(self, tile):
        self.x, self.y = float(tile[0]), float(tile[1])   # in tiles
        self.queue = []

    def add(self, tile):
        self.queue.append(tile)

    def update(self, distance):
        """Move `distance` tiles along the queue (a bit faster if it has fallen behind)."""
        if len(self.queue) > 2:
            distance *= 1 + 0.5 * (len(self.queue) - 2)
        while distance > 0 and self.queue:
            tx, ty = self.queue[0]
            dx, dy = wrapped(tx - self.x, COLS), wrapped(ty - self.y, ROWS)
            gap = abs(dx) + abs(dy)
            if gap <= distance:
                self.x, self.y = float(tx), float(ty)
                distance -= gap
                self.queue.pop(0)
            else:
                self.x += dx / gap * distance
                self.y += dy / gap * distance
                distance = 0
        self.x %= COLS

    def pixel(self):
        return (self.x + 0.5) * TILE_SIZE, (self.y + 0.5) * TILE_SIZE


# ---------------------------------------------------------------- menu
def run_menu(view, clock, choice):
    """Returns [player choice, difficulty choice, enemies choice], or None to quit."""
    rows = [("PLAYER", ["YOU", "AI"]), ("DIFFICULTY", list(DIFFICULTIES)),
            ("ENEMIES", [str(n) for n in range(1, MAX_ENEMIES + 1)])]
    missing = [os.path.basename(p) for p in (PRETRAINED_COACH, PRETRAINED_PLAYER) if not os.path.exists(p)]
    note = ""
    if missing:
        note = f"Can't find {' and '.join(missing)}  (see the terminal)"
        print(f"\nCan't find the trained AI file(s): {', '.join(missing)}")
        print(f"Put them in this folder:\n    {PRETRAINED_DIR}")
        print(f"(or right next to main.py in:\n    {BASE_DIR} )\n")
    selected = 0
    pygame.display.set_caption("Maze Game")

    while True:
        clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return None
            if event.key in (pygame.K_UP, pygame.K_w):
                selected = (selected - 1) % len(rows)
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                selected = (selected + 1) % len(rows)
            elif event.key in (pygame.K_LEFT, pygame.K_a):
                choice[selected] = (choice[selected] - 1) % len(rows[selected][1])
            elif event.key in (pygame.K_RIGHT, pygame.K_d):
                choice[selected] = (choice[selected] + 1) % len(rows[selected][1])
            elif event.key in ENTER_KEYS and not note:
                return choice

        view.draw_menu([(label, options, choice[i]) for i, (label, options) in enumerate(rows)],
                       selected, note)
        pygame.display.flip()


# ---------------------------------------------------------------- a game (or training)
def run_game(view, clock, game, human):
    """
    game is a Match (playing) or a Trainer (training). Both have .env, .step(),
    .new_game(), .handle_event(), .end_message() and .status_lines().
    Returns "menu" or "quit".
    """
    env = game.env
    speed_i, paused, owed = 0, False, 0.0
    overlay = True   # V toggles the arrows, paths and role tags on the maze
    p_from = p_to = env.tile(env.player)
    gliders = [Glider(env.tile(e)) for e in env.enemies]
    msg = {"text": None, "time": 0.0, "then": None, "enter": False}

    def snap_enemies():
        nonlocal gliders
        if len(gliders) != env.n_enemies:  # training can change the number of enemies
            gliders = [Glider(env.tile(e)) for e in env.enemies]
        for glider, e in zip(gliders, env.enemies):
            glider.snap(env.tile(e))

    def show(title, subtitle, seconds, then=None, enter=False):
        msg.update(text=(title, subtitle), time=seconds, then=then, enter=enter)

    def game_step():
        nonlocal p_from, p_to
        p_from = p_to
        before = list(env.enemies)
        event, done = game.step()
        p_to = env.tile(env.player)
        if event in ("level", "life") or done:  # jumps back to start spots / game over: no sliding
            p_from = p_to
            snap_enemies()
        else:
            for glider, old, new in zip(gliders, before, env.enemies):
                if new != old:
                    glider.add(env.tile(new))
        return event, done

    def start_next_game():
        nonlocal p_from, p_to, owed
        game.new_game()
        p_from = p_to = env.tile(env.player)
        snap_enemies()
        owed = 0.0
        if human:
            show("GET READY", "arrows / WASD to move", READY_TIME)

    if human:
        show("GET READY", "arrows / WASD to move", READY_TIME)

    while True:
        dt = min(clock.tick(FPS) / 1000, 0.1)
        speed = 1 if human else SPEEDS[speed_i]

        # 1. Keys
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            game.handle_event(event)
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return "menu"
            if msg["enter"] and event.key in ENTER_KEYS:
                msg["time"] = 0  # closes the message below
            elif human and event.key in KEY_ACTIONS and game.keyboard.moving is None and not msg["text"]:
                owed = max(owed, 1.0)  # standing still: react to the key right away
            elif not human and event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                speed_i = min(speed_i + 1, len(SPEEDS) - 1)
            elif not human and event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                speed_i = max(speed_i - 1, 0)
            elif not human and event.key == pygame.K_p:
                paused = not paused
            elif event.key == pygame.K_v:
                overlay = not overlay

        # 2. Run the game
        if msg["text"]:
            if not paused:
                msg["time"] -= dt
            if msg["time"] <= 0:
                then = msg["then"]
                msg.update(text=None, then=None, enter=False)
                owed = 0.0
                if then:
                    then()
        elif paused:
            pass
        elif speed is None:
            # As fast as possible: keep stepping for most of this frame, then draw
            stop_at = time.perf_counter() + 0.75 / FPS
            while time.perf_counter() < stop_at:
                _, done = game_step()
                if done:
                    start_next_game()
        else:
            owed += dt * PLAYER_SPEED * speed
            while owed >= 1:
                owed -= 1
                event, done = game_step()
                pause = 1.5 / speed if speed <= 4 else 0  # messages only at slow speeds
                if done:
                    title = game.end_message(env.result)
                    if human:
                        show(title, "ENTER = play again     ESC = menu", FOREVER, start_next_game, enter=True)
                    elif pause:
                        show(title, f"game {game.games}  -  next game starting...", pause, start_next_game)
                    else:
                        start_next_game()
                    break
                if event == "life" and (human or pause):
                    left = game.lives
                    show("CAUGHT!", f"{left} {'life' if left == 1 else 'lives'} left", 1.5 if human else pause)
                    if human:
                        game.keyboard.reset()
                    break
                if event == "level" and (human or pause):
                    show(f"LEVEL {env.level - 1} CLEAR!", f"on to level {env.level}",
                         1.0 if human else pause * 0.6)
                    break

        # 3. Draw. At slow speeds slide smoothly between tiles; when fast, just jump.
        smooth = speed is not None and speed <= 4 and not msg["text"] and not paused
        t = min(owed, 1.0) if smooth else 1.0
        speed_text = "MAX" if speed is None else f"x{speed}"
        if smooth:
            for glider in gliders:  # enemies glide at their own average speed
                glider.update(env.enemy_speed * PLAYER_SPEED * speed * dt)
        elif not paused and not msg["text"]:
            snap_enemies()          # fast forward: just jump
        enemies_xy = [glider.pixel() for glider in gliders]
        view.draw(env, between(p_from, p_to, t), enemies_xy,
                  game.status_lines(speed_text, paused), msg["text"], getattr(game, "lives", None),
                  thinking=game.thinking(), overlay=overlay)
        pygame.display.flip()


# ---------------------------------------------------------------- start
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="watch both AIs learn")
    parser.add_argument("--new", action="store_true", help="with --train: start from zero")
    args = parser.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH + PANEL_WIDTH, WINDOW_HEIGHT + STATUS_HEIGHT))
    clock = pygame.time.Clock()
    view = View(screen)

    if args.train:
        resume = os.path.exists(PLAYER_MODEL) and os.path.exists(COACH_MODEL) and not args.new
        print("Continuing your saved training." if resume else "Training from zero.")
        pygame.display.set_caption("Maze Game - training: player AI vs enemy AI")
        trainer = Trainer(resume=resume)
        run_game(view, clock, trainer, human=False)
        trainer.save()
        print(f"Saved ({trainer.games} training games in total) to the models folder.")
        print("To play against your own trained enemy, copy models/*.npz into the pretrained folder.")
    else:
        choice = [0, 1, 1]  # YOU, MEDIUM, 2 enemies
        while True:
            choice = run_menu(view, clock, choice)
            if choice is None:
                break
            match = Match(list(DIFFICULTIES)[choice[1]], human=choice[0] == 0, n_enemies=choice[2] + 1)
            who = "you" if match.human else "player AI"
            pygame.display.set_caption(f"Maze Game - {who} vs {choice[2] + 1} enemies ({match.difficulty})")
            if run_game(view, clock, match, human=match.human) == "quit":
                break

    pygame.quit()


if __name__ == "__main__":
    main()
