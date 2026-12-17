import pygame
from settings import TILE_SIZE, COLS, ROWS, WIDTH, HEIGHT

# The maze as a grid, one character per 8x8 tile of assets/maze.png:
#   '#' = wall    '.' = open path    'P' = player start
# The picture is what you see; this grid is what the game uses for walls.
# If you change a wall here, change the picture too so they still match.
LAYOUT = [
    "############################",
    "############################",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#..........................#",
    "#.####.##.########.##.####.#",
    "#.####.##.########.##.####.#",
    "#......##....##....##......#",
    "######.#####.##.#####.######",
    "######.#####.##.#####.######",
    "######.##..........##.######",
    "######.##.###..###.##.######",
    "######.##.#......#.##.######",
    "..........#......#..........",  # side tunnels: left and right edges connect
    "######.##.#......#.##.######",
    "######.##.########.##.######",
    "######.##..........##.######",
    "######.##.########.##.######",
    "######.##.########.##.######",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#...##.......P........##...#",
    "###.##.##.########.##.##.###",
    "###.##.##.########.##.##.###",
    "#......##....##....##......#",
    "#.##########.##.##########.#",
    "#.##########.##.##########.#",
    "#..........................#",
    "############################",
]


class Maze:
    def __init__(self, image_path):
        image = pygame.image.load(image_path).convert()
        # scale() keeps the pixels sharp, so it looks exactly like the original
        self.image = pygame.transform.scale(image, (WIDTH, HEIGHT))
        self.player_start = self.find("P")

        # Debug overlay (press G): highlights every open tile
        self.grid_overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pad = TILE_SIZE // 8
        for row in range(ROWS):
            for col in range(COLS):
                if not self.is_wall(col, row):
                    rect = (col * TILE_SIZE + pad, row * TILE_SIZE + pad,
                            TILE_SIZE - 2 * pad, TILE_SIZE - 2 * pad)
                    self.grid_overlay.fill((255, 200, 0, 90), rect)

    def find(self, char):
        for row, line in enumerate(LAYOUT):
            col = line.find(char)
            if col != -1:
                return col, row
        raise ValueError(f"'{char}' not found in LAYOUT")

    def is_wall(self, col, row):
        # % wraps around the edges, so the tunnels lead to the other side
        return LAYOUT[row % ROWS][col % COLS] == "#"

    def draw(self, screen):
        screen.blit(self.image, (0, 0))

    def draw_grid(self, screen):
        screen.blit(self.grid_overlay, (0, 0))
