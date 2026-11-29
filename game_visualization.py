# script to visualize how the trained agent plays the game
# creates the gifs shown in the README
import numpy as np
import torch
import json
import matplotlib
matplotlib.use('Agg')
from agent import DeepQLearningAgent
from game_environment import Snake
from utils import visualize_game

# some global variables
version = 'v17.1'
iteration = 175000
max_time_limit = 398
games_per_board = 4

with open('model_config/{:s}.json'.format(version), 'r') as f:
    m = json.loads(f.read())
    board_size = m['board_size']
    frames = m['frames'] # keep frames >= 2
    n_actions = m['n_actions']

# setup the agent and load the trained weights
agent = DeepQLearningAgent(board_size=board_size, frames=frames,
                           n_actions=n_actions, buffer_size=10, version=version)
agent.load_model(file_path='models/{:s}'.format(version), iteration=iteration)

# the boards to play on, (file name tag, obstacles, obstacles board file, games)
# obstacles_board        : boards the agent was trained on (8 obstacles)
# obstacles_board_test_8 : out of sample boards (8 obstacles)
# no obstacles           : plain board with only the border
# obstacles_board_test_14: board with more obstacles (14)
boards = [('', True, 'obstacles_board', games_per_board),
          ('_oos', True, 'obstacles_board_test_8', 2),
          ('_no_ob', False, 'obstacles_board', 1),
          ('_14_ob', True, 'obstacles_board_test_14', 1)]

np.random.seed(42)
torch.manual_seed(42)
for tag, obstacles, obstacles_board, games in boards:
    env = Snake(board_size=board_size, frames=frames, max_time_limit=max_time_limit,
                obstacles=obstacles, version=version, obstacles_board=obstacles_board)
    for i in range(games):
        path = 'images/game_visual_{:s}_{:d}{:s}_{:d}.gif'.format(version, iteration, tag, i)
        time_steps, score = visualize_game(env, agent, path=path,
                                           debug=False, animate=True, fps=12)
        print('{:s} time {:d} score {:d}'.format(path, time_steps, score))
