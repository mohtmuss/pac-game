import random
import pygame
from settings import TILE_SIZE, COLS, ROWS

FRUIT_KINDS = ["apple", "orange", "lemon"]


class Fruit:
    def __init__(self, col, row, kind):
        self.col, self.row = col, row
        self.kind = kind

    def draw(self, surface):
        cx = round((self.col + 0.5) * TILE_SIZE)
        cy = round((self.row + 0.5) * TILE_SIZE)
        r = round(TILE_SIZE * 0.42)       # fruit size scales with the tile size
        u = max(1, TILE_SIZE // 12)       # small unit for stems, leaves and shine
        leaf = (60, 190, 70)
        shine = (255, 255, 255)

        if self.kind == "apple":
            red = (215, 35, 45)
            body = cy + u
            pygame.draw.circle(surface, red, (cx - r // 3, body), r - u)   # two circles side by side
            pygame.draw.circle(surface, red, (cx + r // 3, body), r - u)   # give the apple its shape
            pygame.draw.line(surface, (120, 75, 30), (cx, body - r + 2 * u), (cx + u, body - r - u), u + 1)
            pygame.draw.ellipse(surface, leaf, (cx + u, body - r - 2 * u, 4 * u, 2 * u))
            pygame.draw.circle(surface, shine, (cx - r // 2, body - r // 3), u)
        elif self.kind == "orange":
            pygame.draw.circle(surface, (255, 145, 25), (cx, cy + u), r)
            pygame.draw.ellipse(surface, leaf, (cx, cy - r - u, 4 * u, 2 * u))
            pygame.draw.circle(surface, shine, (cx - r // 2, cy - r // 3), u)
        else:  # lemon
            yellow = (250, 225, 60)
            pygame.draw.ellipse(surface, yellow, (cx - r, cy - r + 2 * u, 2 * r, 2 * r - 3 * u))
            pygame.draw.circle(surface, yellow, (cx - r, cy + u), u + 1)   # pointy ends
            pygame.draw.circle(surface, yellow, (cx + r, cy + u), u + 1)
            pygame.draw.circle(surface, shine, (cx - r // 2, cy - r // 4), u)


def spawn_fruits(maze, count, avoid):
    """Put `count` fruits on random open tiles, never on a tile in `avoid`."""
    open_tiles = [(col, row)
                  for row in range(ROWS) for col in range(COLS)
                  if not maze.is_wall(col, row) and (col, row) not in avoid]
    spots = random.sample(open_tiles, min(count, len(open_tiles)))
    return [Fruit(col, row, random.choice(FRUIT_KINDS)) for col, row in spots]
