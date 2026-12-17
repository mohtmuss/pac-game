import os

# ---------- Maze size ----------
TILE = 8          # one tile in the original maze image is 8x8 pixels
SCALE = 3         # enlarge the 224x256 image so it isn't tiny (use 2 on small screens)
TILE_SIZE = TILE * SCALE

COLS, ROWS = 28, 32
WIDTH, HEIGHT = COLS * TILE_SIZE, ROWS * TILE_SIZE   # size of the maze area

# ---------- Window ----------
HUD_HEIGHT = 2 * TILE_SIZE    # score bar above the maze
WINDOW_WIDTH, WINDOW_HEIGHT = WIDTH, HEIGHT + HUD_HEIGHT

# ---------- Game ----------
FPS = 60
BG_COLOR = (0, 0, 0)
TEXT_COLOR = (255, 255, 255)
WARNING_COLOR = (255, 80, 80)   # timer color when time is almost up

PLAYER_COLOR = (80, 220, 100)
PLAYER_SPEED = 9  # tiles per second while holding a direction key

# ---------- Levels ----------
MAX_LEVEL = 5                 # beat this level to win
FIRST_LEVEL_FRUITS = 5        # fruit on level 1
EXTRA_FRUITS_PER_LEVEL = 3    # each new level adds this many more
LEVEL_CLEAR_PAUSE = 1.5       # seconds the "LEVEL CLEAR" message stays up

# ---------- Files ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAZE_IMAGE = os.path.join(BASE_DIR, "assets", "maze.png")

# ---------- Enemies ----------
ENEMY_COLOR = (230, 50, 50)
# Each enemy starts (and restarts every level) at its own spot:
# the middle box, top-left corner, top-right corner, bottom-right corner
ENEMY_STARTS = [(13, 14), (1, 2), (26, 2), (26, 30)]
MAX_ENEMIES = len(ENEMY_STARTS)
ENEMY_SPEED = 0.8        # speed while TRAINING (1.0 = as fast as the player, 0.8 = 4 of every 5 steps)

# ---------- When you play ----------
LIVES = 3   # caught = lose a life, everyone goes back to their start spots (1 = one hit and it's over)

# The enemies are always the same trained AI. Difficulty changes how fast they move
# (1.0 = as fast as the player) and how often they make a random move (a "mistake").
DIFFICULTIES = {
    "EASY":   {"speed": 0.55, "mistakes": 0.50},
    "MEDIUM": {"speed": 0.65, "mistakes": 0.30},
    "HARD":   {"speed": 0.80, "mistakes": 0.10},
}
ENEMY_SLOWDOWN = 0.07   # enemies get this much slower for each extra enemy (they hunt as a team)
PRETRAINED_DIR = os.path.join(BASE_DIR, "pretrained")   # the ready-made AIs used when you play
