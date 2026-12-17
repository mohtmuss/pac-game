"""Draws the game: maze, fruit, player, enemies, score bar, stats bar, and the thinking panel."""
import math

import numpy as np
import pygame

from fruit import Fruit, FRUIT_KINDS
from maze import Maze
from settings import (WIDTH, HEIGHT, TILE_SIZE, HUD_HEIGHT, WINDOW_WIDTH, WINDOW_HEIGHT,
                      BG_COLOR, TEXT_COLOR, WARNING_COLOR, MAZE_IMAGE, MAX_LEVEL,
                      PLAYER_COLOR, ENEMY_COLOR)

STATUS_HEIGHT = 3 * TILE_SIZE  # stats bar under the maze
# Slightly different reds so you can tell the enemies apart
ENEMY_SHADES = [ENEMY_COLOR, (235, 95, 45), (195, 35, 85), (250, 70, 130)]
PLAYER_TEXT = (120, 230, 140)
ENEMY_TEXT = (255, 110, 110)

PANEL_WIDTH = 330             # the thinking panel on the right
PANEL_BG = (12, 16, 28)
GOOD, OKAY, BAD = (90, 220, 110), (240, 200, 60), (235, 80, 70)
ATTACK_COLOR, DEFEND_COLOR = (255, 90, 90), (90, 160, 255)
GRAY = (150, 160, 180)
MOOD_COLORS = {"good": GOOD, "wait": OKAY, "danger": BAD}


def score_color(t):
    """0 = red (bad) ... 0.5 = yellow ... 1 = green (good)"""
    t = min(max(t, 0.0), 1.0)
    a, b, u = (BAD, OKAY, t * 2) if t < 0.5 else (OKAY, GOOD, (t - 0.5) * 2)
    return tuple(round(a[i] + (b[i] - a[i]) * u) for i in range(3))


def normalize(values):
    """Scale the non-missing values to 0..1 (missing stay missing)."""
    v = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(v), np.nanmax(v)
    return (v - lo) / (hi - lo) if hi - lo > 1e-9 else np.where(np.isnan(v), np.nan, 1.0)


def center_of(tile):
    return (tile[0] + 0.5) * TILE_SIZE, (tile[1] + 0.5) * TILE_SIZE


def draw_arrow(surface, start, direction, length, color, width, outline=None):
    dx, dy = direction
    x0, y0 = start
    x1, y1 = x0 + dx * length, y0 + dy * length
    head = max(width * 2.2, 8)
    px, py = -dy, dx  # perpendicular
    tip = (x1 + dx * head, y1 + dy * head)
    left = (x1 + px * head * 0.7, y1 + py * head * 0.7)
    right = (x1 - px * head * 0.7, y1 - py * head * 0.7)
    if outline:
        pygame.draw.line(surface, outline, (x0, y0), (x1, y1), width + 4)
        pygame.draw.polygon(surface, outline, [tip, left, right], 0)
        pygame.draw.polygon(surface, outline, [tip, left, right], 3)
    pygame.draw.line(surface, color, (x0, y0), (x1, y1), width)
    pygame.draw.polygon(surface, color, [tip, left, right])


def draw_player(surface, x, y):
    r = int(TILE_SIZE * 0.75)
    for dx in (0, -WIDTH, WIDTH):  # copies so it slides smoothly through the tunnels
        pygame.draw.circle(surface, PLAYER_COLOR, (round(x + dx), round(y)), r)


def draw_enemy(surface, x, y, look_x, look_y, spin, color=ENEMY_COLOR):
    """A red spiky ball whose eyes follow the player."""
    r = TILE_SIZE * 0.8
    for dx in (0, -WIDTH, WIDTH):
        cx, cy = x + dx, y
        points = []
        for i in range(16):
            angle = i * math.pi / 8 + spin
            radius = r if i % 2 == 0 else r * 0.7
            points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
        pygame.draw.polygon(surface, color, points)

        # Eyes looking toward the player
        length = math.hypot(look_x, look_y) or 1
        lx, ly = look_x / length * r * 0.1, look_y / length * r * 0.1
        for side in (-1, 1):
            ex, ey = cx + side * r * 0.27, cy - r * 0.08
            pygame.draw.circle(surface, (255, 255, 255), (round(ex), round(ey)), round(r * 0.2))
            pygame.draw.circle(surface, (20, 20, 20), (round(ex + lx), round(ey + ly)), round(r * 0.1))


class View:
    def __init__(self, screen):
        self.screen = screen
        self.maze = Maze(MAZE_IMAGE)
        self.board = pygame.Surface((WIDTH, HEIGHT))
        self.font = pygame.font.Font(None, round(TILE_SIZE * 1.4))
        self.small = pygame.font.Font(None, round(TILE_SIZE * 1.05))
        self.big = pygame.font.Font(None, TILE_SIZE * 4)
        self.tiny = pygame.font.Font(None, 20)
        self.pfont = pygame.font.Font(None, 28)
        self.pbig = pygame.font.Font(None, 34)
        self.shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        self.shade.fill((0, 0, 0, 160))
        self.spin = 0.0

    def draw(self, env, player_xy, enemy_xys, status_lines, message=None, lives=None,
             thinking=None, overlay=True):
        """thinking: {"player": explain_player(...) or None, "team": explain_team(...)}"""
        thinking = thinking or {}
        player_info, team_info = thinking.get("player"), thinking.get("team")

        # ---- Maze area ----
        b = self.board
        b.fill(BG_COLOR)
        self.maze.draw(b)
        if overlay and not message:
            self._draw_paths(b, env, player_info, team_info)
        for i in env.fruits:
            col, row = env.tile(i)
            Fruit(col, row, FRUIT_KINDS[(col * 7 + row * 13) % len(FRUIT_KINDS)]).draw(b)
        if overlay and player_info and not message:
            self._draw_player_arrows(b, player_xy, player_info)
        draw_player(b, *player_xy)
        self.spin += 0.03
        for i, (ex, ey) in enumerate(enemy_xys):
            draw_enemy(b, ex, ey, player_xy[0] - ex, player_xy[1] - ey, self.spin + i,
                       ENEMY_SHADES[i % len(ENEMY_SHADES)])
        if overlay and team_info and not message:
            for (ex, ey), (role, _) in zip(enemy_xys, team_info["jobs"]):
                self._draw_badge(b, ex, ey - TILE_SIZE * 1.25, role)

        self.screen.fill(BG_COLOR)
        self.screen.blit(b, (0, HUD_HEIGHT))
        self._draw_hud(env, lives)
        if message:
            self._draw_message(*message)
        self._draw_status(status_lines)
        self._draw_panel(player_info, team_info, overlay)

    # ---------- Overlays on the maze ----------
    def _dots(self, surface, env, tiles, color, every=1, radius=3):
        for n, t in enumerate(tiles):
            if n % every == 0:
                x, y = center_of(env.tile(t))
                pygame.draw.circle(surface, color, (round(x), round(y)), radius)

    def _draw_paths(self, surface, env, player_info, team_info):
        if team_info:
            for role, tiles, target in team_info["paths"]:
                color = ATTACK_COLOR if role == "ATTACK" else DEFEND_COLOR
                self._dots(surface, env, tiles, color, every=2, radius=3)
                if role == "DEFEND":  # ring around the fruit it guards
                    x, y = center_of(env.tile(target))
                    pygame.draw.circle(surface, DEFEND_COLOR, (round(x), round(y)), round(TILE_SIZE * 0.75), 2)
        if player_info:
            self._dots(surface, env, player_info["path"], GOOD, every=1, radius=3)
            x, y = center_of(env.tile(player_info["goal"]))
            pygame.draw.circle(surface, GOOD, (round(x), round(y)), round(TILE_SIZE * 0.8), 2)

    def _draw_player_arrows(self, surface, player_xy, info):
        norm = normalize(info["q"])
        for a, d in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
            if np.isnan(norm[a]):
                continue
            start = (player_xy[0] + d[0] * TILE_SIZE * 0.8, player_xy[1] + d[1] * TILE_SIZE * 0.8)
            length = TILE_SIZE * (0.4 + 1.0 * norm[a])
            best = a == info["best"]
            draw_arrow(surface, start, d, length, score_color(norm[a]), 5 if best else 3,
                       outline=(255, 255, 255) if best else None)

    def _draw_badge(self, surface, x, y, role):
        color = ATTACK_COLOR if role == "ATTACK" else DEFEND_COLOR
        img = self.tiny.render(role, True, (255, 255, 255))
        rect = img.get_rect(center=(round(x), round(y)))
        pill = rect.inflate(8, 4)
        pygame.draw.rect(surface, color, pill, border_radius=pill.height // 2)
        surface.blit(img, rect)

    # ---------- The thinking panel ----------
    def _draw_panel(self, player_info, team_info, overlay, menu=False):
        x0, pad = WINDOW_WIDTH, 18
        full_height = WINDOW_HEIGHT + STATUS_HEIGHT
        self.screen.fill(PANEL_BG, (x0, 0, PANEL_WIDTH, full_height))
        pygame.draw.line(self.screen, (40, 50, 75), (x0, 0), (x0, full_height), 2)
        left, right = x0 + pad, x0 + PANEL_WIDTH - pad
        if menu:
            lines = [("THE THINKING PANEL", GRAY), ("", None),
                     ("During a game, this side shows", TEXT_COLOR), ("how the AIs make decisions:", TEXT_COLOR), ("", None),
                     ("ENEMY TEAM", ENEMY_TEXT), ("A coach AI decides about once a", TEXT_COLOR),
                     ("second how many enemies ATTACK", TEXT_COLOR), ("and how many DEFEND the fruit.", TEXT_COLOR),
                     ("", None), ("PLAYER AI  (PLAYER = AI)", PLAYER_TEXT), ("How good each direction looks,", TEXT_COLOR),
                     ("whether it's going for fruit or", TEXT_COLOR), ("escaping, and why.", TEXT_COLOR)]
            for i, (line, color) in enumerate(lines):
                if line:
                    self._text(self.tiny if color in (GRAY, TEXT_COLOR) else self.pfont, line, color,
                               midleft=(left, 26 + i * 24))
            return

        # --- Player ---
        y = 22
        self._text(self.tiny, "PLAYER  -  WHAT IT'S THINKING", GRAY, midleft=(left, y))
        if player_info is None:
            self._text(self.pfont, "YOU ARE PLAYING", PLAYER_TEXT, midleft=(left, y + 34))
            self._text(self.tiny, "(pick PLAYER = AI in the menu to see", GRAY, midleft=(left, y + 66))
            self._text(self.tiny, " how the player AI decides)", GRAY, midleft=(left, y + 84))
            y += 110
        else:
            self._text(self.pbig, player_info["intent"], MOOD_COLORS[player_info["mood"]],
                       midleft=(left, y + 34))
            y += 64
            # Compass: one arrow per direction, longer and greener = better
            norm = normalize(player_info["q"])
            cx, cy = left + 62, y + 70
            pygame.draw.circle(self.screen, PLAYER_COLOR, (cx, cy), 12)
            for a, d in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
                if np.isnan(norm[a]):
                    pygame.draw.circle(self.screen, (60, 65, 80), (cx + d[0] * 34, cy + d[1] * 34), 4)
                    continue
                best = a == player_info["best"]
                draw_arrow(self.screen, (cx + d[0] * 16, cy + d[1] * 16), d, 12 + 26 * norm[a],
                           score_color(norm[a]), 6 if best else 4, outline=(255, 255, 255) if best else None)
            # Scores per direction
            bx, bw = left + 140, right - (left + 140) - 44
            for a, name in enumerate(["LEFT", "RIGHT", "UP", "DOWN"]):
                ry = y + 18 + a * 34
                best = a == player_info["best"]
                self._text(self.tiny, name, (255, 255, 255) if best else GRAY, midleft=(bx, ry - 9))
                pygame.draw.rect(self.screen, (35, 42, 60), (bx, ry, bw, 10), border_radius=3)
                if np.isnan(norm[a]):
                    self._text(self.tiny, "wall", (90, 95, 110), midleft=(bx + bw + 6, ry + 5))
                    continue
                pygame.draw.rect(self.screen, score_color(norm[a]), (bx, ry, max(4, round(bw * norm[a])), 10),
                                 border_radius=3)
                self._text(self.tiny, f"{player_info['q'][a]:.1f}", (255, 255, 255) if best else GRAY,
                           midleft=(bx + bw + 6, ry + 5))
            y += 150
            self._text(self.tiny, "WHY:", GRAY, midleft=(left, y))
            for i, reason in enumerate(player_info["reasons"]):
                self._text(self.tiny, reason, TEXT_COLOR, midleft=(left, y + 20 + i * 20))
            y += 84

        # --- Enemy team ---
        y += 14
        pygame.draw.line(self.screen, (40, 50, 75), (left, y), (right, y), 1)
        y += 22
        self._text(self.tiny, "ENEMY TEAM  -  THE COACH'S PLAN", GRAY, midleft=(left, y))
        if team_info:
            k, d = team_info["attackers"], team_info["defenders"]
            img1 = self.pbig.render(f"{k} ATTACK", True, ATTACK_COLOR)
            img2 = self.pbig.render(f"  {d} DEFEND", True, DEFEND_COLOR)
            self.screen.blit(img1, img1.get_rect(midleft=(left, y + 34)))
            self.screen.blit(img2, img2.get_rect(midleft=(left + img1.get_width(), y + 34)))
            y += 66
            if team_info.get("forced"):
                self._text(self.tiny, "STAND-OFF! no fruit eaten in 11 s: attack!", OKAY,
                           midleft=(left, y - 10))
                y += 10
            self._text(self.tiny, "options it weighed (longer = better):", GRAY, midleft=(left, y))
            y += 16
            q = team_info["coach_q"]
            if q is not None:
                n = team_info["n"]
                norm = normalize(q[:n + 1])
                for option in range(n + 1):
                    label = ("all defend" if option == 0 else "all attack" if option == n
                             else f"{option} attack, {n - option} defend")
                    chosen = option == k
                    ry = y + 4 + option * 22
                    self._text(self.tiny, label, (255, 255, 255) if chosen else GRAY, midleft=(left, ry + 5))
                    bx, bw = left + 150, right - (left + 150)
                    pygame.draw.rect(self.screen, (35, 42, 60), (bx, ry, bw, 10), border_radius=3)
                    pygame.draw.rect(self.screen, score_color(norm[option]),
                                     (bx, ry, max(4, round(bw * norm[option])), 10), border_radius=3)
                    if chosen:
                        pygame.draw.rect(self.screen, (255, 255, 255), (bx - 2, ry - 2, bw + 4, 14), 1,
                                         border_radius=4)
                y += 8 + (n + 1) * 22
            # Countdown to the next plan
            from enemy_team import DECIDE_EVERY
            frac = team_info["next_plan"] / DECIDE_EVERY
            self._text(self.tiny, "next plan", GRAY, midleft=(left, y + 6))
            pygame.draw.rect(self.screen, (35, 42, 60), (left + 70, y + 2, right - left - 70, 8), border_radius=3)
            pygame.draw.rect(self.screen, GRAY, (left + 70, y + 2, round((right - left - 70) * frac), 8),
                             border_radius=3)
            y += 28
            for i, (role, job) in enumerate(team_info["jobs"]):
                ry = y + i * 22
                pygame.draw.circle(self.screen, ENEMY_SHADES[i % len(ENEMY_SHADES)], (left + 6, ry), 6)
                color = ATTACK_COLOR if role == "ATTACK" else DEFEND_COLOR
                self._text(self.tiny, f"{role}", color, midleft=(left + 20, ry))
                self._text(self.tiny, f"- {job}", TEXT_COLOR, midleft=(left + 90, ry))

        # --- Legend ---
        y = full_height - 70
        self._text(self.tiny, "On the maze:", GRAY, midleft=(left, y))
        self._text(self.tiny, "arrows = how good each move looks", TEXT_COLOR, midleft=(left, y + 18))
        self._text(self.tiny, "dots = where each one is heading", TEXT_COLOR, midleft=(left, y + 36))
        self._text(self.tiny, "V = " + ("hide" if overlay else "show") + " these on the maze", GRAY,
                   midleft=(left, y + 54))

    def _text(self, font, text, color, **pos):
        img = font.render(text, True, color)
        self.screen.blit(img, img.get_rect(**pos))

    def _draw_hud(self, env, lives):
        y, pad = HUD_HEIGHT // 2, TILE_SIZE
        self._text(self.font, f"FRUIT: {env.score}", TEXT_COLOR, midleft=(pad, y))
        self._text(self.font, f"LEVEL {env.level} / {MAX_LEVEL}", TEXT_COLOR, center=(WIDTH // 2, y))
        right = f"LEFT: {len(env.fruits)}"
        if lives is not None:
            # One small green dot per life left
            r = TILE_SIZE // 4
            for i in range(lives):
                pygame.draw.circle(self.screen, PLAYER_COLOR, (WIDTH - pad - r - i * (3 * r), y), r)
            right_edge = WIDTH - pad - lives * 3 * r - TILE_SIZE // 2
        else:
            right_edge = WIDTH - pad
        self._text(self.font, right, TEXT_COLOR, midright=(right_edge, y))

    def _draw_message(self, title, subtitle):
        self.screen.blit(self.shade, (0, HUD_HEIGHT))
        center_y = HUD_HEIGHT + HEIGHT // 2
        self._text(self.big, title, TEXT_COLOR, center=(WIDTH // 2, center_y - TILE_SIZE * 2))
        self._text(self.font, subtitle, TEXT_COLOR, center=(WIDTH // 2, center_y + TILE_SIZE))

    def _draw_status(self, lines):
        """lines: up to 3 of (left text, right text, color name or None)"""
        top, pad, line = WINDOW_HEIGHT, TILE_SIZE, TILE_SIZE
        self.screen.fill((15, 20, 35), (0, top, WINDOW_WIDTH, STATUS_HEIGHT))
        colors = {None: TEXT_COLOR, "player": PLAYER_TEXT, "enemy": ENEMY_TEXT}
        for i, (left, right, color) in enumerate(lines):
            y = top + line // 2 + 2 + i * line
            self._text(self.small, left, colors[color], midleft=(pad, y))
            if right:
                self._text(self.small, right, colors[color], midright=(WINDOW_WIDTH - pad, y))

    def draw_menu(self, rows, selected, note=""):
        """rows: list of (label, [options], chosen index). The maze stays in the background."""
        self.board.fill(BG_COLOR)
        self.maze.draw(self.board)
        self.screen.fill(BG_COLOR)
        self.screen.blit(self.board, (0, HUD_HEIGHT))
        self.screen.blit(self.shade, (0, HUD_HEIGHT))
        self.screen.blit(self.shade, (0, HUD_HEIGHT))

        cx, y = WIDTH // 2, HUD_HEIGHT + TILE_SIZE * 7
        self._text(self.big, "MAZE GAME", TEXT_COLOR, center=(cx, y))
        y += TILE_SIZE * 5
        for i, (label, options, chosen) in enumerate(rows):
            active = i == selected
            color = (255, 220, 80) if active else TEXT_COLOR
            arrow = ">  " if active else "   "
            self._text(self.font, f"{arrow}{label}", color, midright=(cx - TILE_SIZE // 2, y))
            self._text(self.font, f"<  {options[chosen]}  >", color, midleft=(cx + TILE_SIZE // 2, y))
            y += TILE_SIZE * 2
        y += TILE_SIZE
        self._text(self.font, "Press ENTER to start", TEXT_COLOR, center=(cx, y))
        if note:
            self._text(self.small, note, WARNING_COLOR, center=(cx, y + TILE_SIZE * 2))

        self._draw_panel(None, None, True, menu=True)
        self._draw_status([
            ("UP / DOWN  choose     LEFT / RIGHT  change", "ESC = quit", None),
            ("PLAYER: YOU = keyboard,  AI = the trained player AI", "", "player"),
            ("ENEMIES: a coach AI plans who attacks and who defends", "", "enemy"),
        ])
