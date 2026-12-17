import math
import pygame
from settings import TILE_SIZE, COLS, ROWS, WIDTH, HEIGHT, FPS, PLAYER_COLOR, PLAYER_SPEED

# Arrow keys and WASD both work
KEY_DIRECTIONS = {
    pygame.K_LEFT: (-1, 0), pygame.K_a: (-1, 0),
    pygame.K_RIGHT: (1, 0), pygame.K_d: (1, 0),
    pygame.K_UP: (0, -1),   pygame.K_w: (0, -1),
    pygame.K_DOWN: (0, 1),  pygame.K_s: (0, 1),
}


def tile_center(col, row):
    return (col + 0.5) * TILE_SIZE, (row + 0.5) * TILE_SIZE


class Player:
    def __init__(self, col, row):
        self.x, self.y = tile_center(col, row)  # CENTER of the player, in pixels
        self.direction = (0, 0)                 # where it's moving right now
        self.held_keys = []    # direction keys being held down, newest last
        self.tap = None        # a quick press, so even a short tap moves one tile
        self.speed = PLAYER_SPEED * TILE_SIZE / FPS  # pixels per frame
        self.radius = int(TILE_SIZE * 0.75)
        self.brain = None      # set to a function to let an AI drive instead of the keyboard

    # ---------- Where am I ----------
    @property
    def col(self):
        return int(self.x // TILE_SIZE) % COLS

    @property
    def row(self):
        return int(self.y // TILE_SIZE) % ROWS

    def at_tile_center(self):
        col, row = int(self.x // TILE_SIZE), int(self.y // TILE_SIZE)
        return (self.x, self.y) == tile_center(col, row)

    def next_center(self):
        """Pixel position of the next tile center in the moving direction."""
        dx, dy = self.direction
        pos = self.x if dx else self.y
        u = pos / TILE_SIZE - 0.5  # whole number = exactly on a center
        k = math.floor(u) + 1 if (dx or dy) > 0 else math.ceil(u) - 1
        return (k + 0.5) * TILE_SIZE

    # ---------- Input ----------
    def handle_key_event(self, event):
        if event.key not in KEY_DIRECTIONS:
            return
        if event.type == pygame.KEYDOWN:
            if event.key in self.held_keys:
                self.held_keys.remove(event.key)
            self.held_keys.append(event.key)  # newest key wins
            self.tap = KEY_DIRECTIONS[event.key]
        elif event.type == pygame.KEYUP and event.key in self.held_keys:
            self.held_keys.remove(event.key)

    def release_all(self):
        self.held_keys.clear()
        self.tap = None

    def wanted_direction(self):
        if self.held_keys:
            return KEY_DIRECTIONS[self.held_keys[-1]]
        return self.tap

    # ---------- Movement ----------
    def choose_direction(self, maze, wanted):
        """Called at each tile center: turn, keep going, or stop."""
        col, row = int(self.x // TILE_SIZE), int(self.y // TILE_SIZE)

        # 1. Go the way the player wants, if it's open
        if wanted and not maze.is_wall(col + wanted[0], row + wanted[1]):
            self.direction = wanted
            if wanted == self.tap:
                self.tap = None
            return

        # 2. Not open yet: keep going straight, and turn at the next opening
        dx, dy = self.direction
        if wanted and self.direction != (0, 0) and not maze.is_wall(col + dx, row + dy):
            return

        # 3. Standing still: try any other key that's still held (newest first)
        for key in reversed(self.held_keys):
            hx, hy = KEY_DIRECTIONS[key]
            if not maze.is_wall(col + hx, row + hy):
                self.direction = (hx, hy)
                return

        # 4. No key held, or walls everywhere it wants to go: stop here
        self.direction = (0, 0)
        self.tap = None

    def update(self, maze, can_move=True):
        use_keyboard = can_move and self.brain is None
        wanted = self.wanted_direction() if use_keyboard else None

        # Turning around works anywhere, not only at tile centers
        dx, dy = self.direction
        if wanted and self.direction != (0, 0) and wanted == (-dx, -dy):
            self.direction = wanted
            if wanted == self.tap:
                self.tap = None

        # Move this frame's distance, stopping at every tile center on the way
        # to check for turns and walls, so the player never cuts a corner
        distance = self.speed
        while distance > 0:
            if self.at_tile_center():
                if self.brain and can_move:
                    wanted = self.brain(self)  # the AI decides at every tile
                self.choose_direction(maze, wanted)
                if self.direction == (0, 0):
                    break

            dx, dy = self.direction
            target = self.next_center()
            pos = self.x if dx else self.y
            gap = abs(target - pos)

            if distance >= gap:
                new_pos = target  # land exactly on the center
                distance -= gap
            else:
                new_pos = pos + (dx or dy) * distance
                distance = 0

            if dx:
                self.x = new_pos
            else:
                self.y = new_pos
            self.wrap()

    def wrap(self):
        """Going out one side of a tunnel brings you in the other side."""
        if self.x < 0:
            self.x += WIDTH
        elif self.x >= WIDTH:
            self.x -= WIDTH
        if self.y < 0:
            self.y += HEIGHT
        elif self.y >= HEIGHT:
            self.y -= HEIGHT

    def draw(self, screen):
        center = (round(self.x), round(self.y))
        pygame.draw.circle(screen, PLAYER_COLOR, center, self.radius)
        # A copy one screen-width away, so the player slides smoothly through the tunnel
        pygame.draw.circle(screen, PLAYER_COLOR, (center[0] - WIDTH, center[1]), self.radius)
        pygame.draw.circle(screen, PLAYER_COLOR, (center[0] + WIDTH, center[1]), self.radius)
