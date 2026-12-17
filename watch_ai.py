"""
Watch the AI play the real game.

    python watch_ai.py            # the trained agent (run train.py first)
    python watch_ai.py --random   # an untrained agent that moves randomly, to compare
"""
import argparse
import os
import random

import numpy as np
import pygame

from agent import DQNAgent
from env import MazeGraph, ACTIONS
from game import Game
from settings import WINDOW_WIDTH, WINDOW_HEIGHT, FPS, PLAYER_SPEED
from train import MODEL_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random", action="store_true", help="watch random moves instead")
    args = parser.parse_args()

    agent = None
    if not args.random:
        if not os.path.exists(MODEL_PATH):
            print("No trained agent yet. Run this first:  python train.py")
            return
        agent = DQNAgent.load(MODEL_PATH)

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Maze Game - " + ("random moves" if agent is None else "AI player"))
    clock = pygame.time.Clock()

    graph = MazeGraph()
    game = Game()

    def brain(player):
        """Called every time the player reaches the middle of a tile. Returns a direction."""
        pos = graph.index[(player.col, player.row)]
        valid = graph.valid_actions(pos)
        if agent is None:
            return ACTIONS[random.choice(np.flatnonzero(valid))]

        # Describe the game exactly the way the AI saw it during training
        fruits = [graph.index[(f.col, f.row)] for f in game.fruits]
        prev = ACTIONS.index(player.direction) if player.direction in ACTIONS else None
        steps_left = game.time_left * PLAYER_SPEED  # seconds left -> moves left
        state = graph.features(pos, fruits, steps_left, game.level, prev)
        return ACTIONS[agent.act(state, valid)]

    game.set_brain(brain)

    running = True
    while running:
        dt = min(clock.tick(FPS) / 1000, 0.1)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            else:
                game.handle_event(event)

        game.update(dt)
        game.draw(screen)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
