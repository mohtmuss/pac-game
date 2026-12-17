import math
import pygame
from settings import (WIDTH, HEIGHT, TILE_SIZE, COLS, ROWS, HUD_HEIGHT,
                      BG_COLOR, TEXT_COLOR, WARNING_COLOR, MAZE_IMAGE,
                      MAX_LEVEL, FIRST_LEVEL_FRUITS, EXTRA_FRUITS_PER_LEVEL,
                      SECONDS_PER_FRUIT, LEVEL_CLEAR_PAUSE)
from maze import Maze
from player import Player
from fruit import spawn_fruits

AI_RESTART_DELAY = 3  # seconds before the AI starts a new game after winning or losing

# The game is always in one of these states:
#   "start"       -> title screen, waiting for SPACE
#   "playing"     -> moving around collecting fruit
#   "level_clear" -> short pause between levels
#   "game_over"   -> time ran out
#   "win"         -> finished the last level


class Game:
    def __init__(self):
        self.maze = Maze(MAZE_IMAGE)
        self.board = pygame.Surface((WIDTH, HEIGHT))  # maze area, drawn under the HUD
        self.font = pygame.font.Font(None, round(TILE_SIZE * 1.4))
        self.big_font = pygame.font.Font(None, TILE_SIZE * 4)
        self.show_grid = False
        self.state = "start"
        self.brain = None      # the AI controlling the player (see main.py)
        self.new_game()

    def set_brain(self, brain):
        """Let an AI play: it starts right away and keeps starting new games."""
        self.brain = brain
        self.player.brain = brain
        self.state = "playing"

    # ---------- Setup ----------
    def new_game(self):
        self.player = Player(*self.maze.player_start)
        self.player.brain = self.brain
        self.level = 1
        self.score = 0
        self.start_level()

    def start_level(self):
        count = FIRST_LEVEL_FRUITS + (self.level - 1) * EXTRA_FRUITS_PER_LEVEL
        self.fruits = spawn_fruits(self.maze, count, avoid={(self.player.col, self.player.row)})
        self.time_left = count * SECONDS_PER_FRUIT

    # ---------- Events ----------
    def handle_event(self, event):
        if event.type == pygame.WINDOWFOCUSLOST:
            self.player.release_all()  # don't keep moving if the window loses focus
            return
        if event.type not in (pygame.KEYDOWN, pygame.KEYUP):
            return

        self.player.handle_key_event(event)  # always track which keys are held

        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_g:
            self.show_grid = not self.show_grid  # tile overlay for checking walls
        elif event.key in (pygame.K_SPACE, pygame.K_RETURN):
            if self.state in ("game_over", "win"):
                self.new_game()
            if self.state in ("start", "game_over", "win"):
                self.player.tap = None  # ignore arrow taps made on the menu
                self.state = "playing"

    # ---------- Update ----------
    def update(self, dt):
        if self.state == "playing":
            self.player.update(self.maze)
            self.collect_fruit()
            self.time_left -= dt

            if not self.fruits:
                if self.level == MAX_LEVEL:
                    self.state = "win"
                    self.restart_timer = AI_RESTART_DELAY
                else:
                    self.state = "level_clear"
                    self.pause = LEVEL_CLEAR_PAUSE
            elif self.time_left <= 0:
                self.time_left = 0
                self.state = "game_over"
                self.restart_timer = AI_RESTART_DELAY

        elif self.state == "level_clear":
            self.player.update(self.maze, can_move=False)  # finish sliding onto the tile, then stop
            self.pause -= dt
            if self.pause <= 0:
                self.level += 1
                self.start_level()
                self.state = "playing"

        elif self.state in ("win", "game_over") and self.brain:
            self.restart_timer -= dt  # the AI starts the next game by itself
            if self.restart_timer <= 0:
                self.new_game()
                self.state = "playing"

    def collect_fruit(self):
        # The tile under the player's center (% handles the tunnel edges)
        col = int(self.player.x // TILE_SIZE) % COLS
        row = int(self.player.y // TILE_SIZE) % ROWS
        for fruit in self.fruits:
            if (fruit.col, fruit.row) == (col, row):
                self.fruits.remove(fruit)
                self.score += 1
                break

    # ---------- Draw ----------
    def draw(self, screen):
        # Maze area
        self.board.fill(BG_COLOR)
        self.maze.draw(self.board)
        if self.show_grid:
            self.maze.draw_grid(self.board)
        for fruit in self.fruits:
            fruit.draw(self.board)
        self.player.draw(self.board)

        screen.fill(BG_COLOR)
        screen.blit(self.board, (0, HUD_HEIGHT))
        self.draw_hud(screen)

        # Messages on top
        if self.brain:
            again = f"Next game in {math.ceil(self.restart_timer)}..." if self.state in ("win", "game_over") else ""
        else:
            again = "Press SPACE to play again"

        if self.state == "start":
            self.draw_message(screen, "MAZE GAME", [
                "Collect all the fruit before time runs out",
                "Arrow keys or WASD to move",
                "Press SPACE to start",
            ])
        elif self.state == "level_clear":
            self.draw_message(screen, f"LEVEL {self.level} CLEAR!", [
                f"Get ready for level {self.level + 1}",
            ])
        elif self.state == "game_over":
            self.draw_message(screen, "TIME'S UP!", [
                f"Fruit collected: {self.score}",
                f"Reached level {self.level}",
                again,
            ])
        elif self.state == "win":
            self.draw_message(screen, "AI WINS!" if self.brain else "YOU WIN!", [
                f"Fruit collected: {self.score}",
                again,
            ])

    def draw_hud(self, screen):
        y = HUD_HEIGHT // 2
        pad = TILE_SIZE

        fruit_text = self.font.render(f"FRUIT: {self.score}", True, TEXT_COLOR)
        screen.blit(fruit_text, fruit_text.get_rect(midleft=(pad, y)))

        level_text = self.font.render(f"LEVEL {self.level} / {MAX_LEVEL}", True, TEXT_COLOR)
        screen.blit(level_text, level_text.get_rect(center=(WIDTH // 2, y)))

        seconds = math.ceil(self.time_left)
        time_color = WARNING_COLOR if seconds <= 5 else TEXT_COLOR
        right_text = self.font.render(f"LEFT: {len(self.fruits)}   TIME: {seconds}", True, time_color)
        screen.blit(right_text, right_text.get_rect(midright=(WIDTH - pad, y)))

    def draw_message(self, screen, title, lines):
        # Darken the maze so the text stands out
        shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 170))
        screen.blit(shade, (0, HUD_HEIGHT))

        center_y = HUD_HEIGHT + HEIGHT // 2
        title_img = self.big_font.render(title, True, TEXT_COLOR)
        screen.blit(title_img, title_img.get_rect(center=(WIDTH // 2, center_y - TILE_SIZE * 3)))

        for i, line in enumerate(lines):
            img = self.font.render(line, True, TEXT_COLOR)
            screen.blit(img, img.get_rect(center=(WIDTH // 2, center_y + i * TILE_SIZE * 1.6)))
