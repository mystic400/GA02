# Snake Reinforcement Learning

Code for training a Deep Q Learning agent (PyTorch) to play the game of Snake on boards with obstacles.
The agent takes the last 2 frames of the game as input (image) and predicts the action values (Q values)
for the 4 possible moves. The model version used is **v17.1**.
***
Sample games from the trained [agent](models/v17.1/model_175000.pt) on the training boards<br>
<img width="400" height="400" src="images/game_visual_v17.1_175000_0.gif" alt="model v17.1 agent"><img width="400" height="400" src="images/game_visual_v17.1_175000_1.gif" alt="model v17.1 agent">
<img width="400" height="400" src="images/game_visual_v17.1_175000_2.gif" alt="model v17.1 agent"><img width="400" height="400" src="images/game_visual_v17.1_175000_3.gif" alt="model v17.1 agent">

Each frame shows the time step, the score (food eaten) and the Q values the network predicts for the 4 actions.
Light green is the head of the snake, dark green the body, red the food and dark gray the border/obstacles.
***

## Code Structure
| File | Description |
|------|-------------|
| [agent.py](agent.py) | `DeepQLearningAgent`, the PyTorch Q network (`DQNModel`, built from the json config) and the training step |
| [game_environment.py](game_environment.py) | The snake environments, `Snake` (single game) and `SnakeNumpy` (many games in parallel) |
| [replay_buffer.py](replay_buffer.py) | `ReplayBufferNumpy`, the experience replay buffer |
| [training.py](training.py) | Complete code to train the agent |
| [utils.py](utils.py) | `play_game2` to play games with the agent, `visualize_game` to create the game gifs |
| [game_visualization.py](game_visualization.py) | Creates the sample game gifs in this README |
| [comparison_plots.py](comparison_plots.py) | Plots the training curve |
| [weights_visualization.py](weights_visualization.py) | Visualizes the first conv layer weights and activations |
| [obstacles_board_generator.py](obstacles_board_generator.py) | Generates random connected boards with obstacles |
| [model_config/v17.1.json](model_config/v17.1.json) | Board, buffer and network settings of v17.1 |
| [model_versions.json](model_versions.json) | Summary of the v17.1 hyperparameters |

Key points for the SnakeNumpy class
* Use the games argument to decide the number of games to play in parallel
* Set frame_mode to True for continuously running the game, any completed game is immediately reset
* When performing reset, use the stateful argument to decide whether to do a hard reset or not
* Set obstacles to True to play on the boards saved in `models/v17.1/obstacles_board`

```python
import numpy as np
from game_environment import SnakeNumpy
from agent import DeepQLearningAgent

game_count = 10
env = SnakeNumpy(board_size=10, frames=2, max_time_limit=998, games=game_count,
                 frame_mode=False, obstacles=True, version='v17.1')
agent = DeepQLearningAgent(board_size=10, frames=2, n_actions=env.get_num_actions(),
                           buffer_size=10000, version='v17.1')
state = env.reset() # first manual reset required to initialize few variables
done = np.zeros((game_count,), dtype=np.uint8)
epsilon = 0.1
while(not done.all()):
    legal_moves = env.get_legal_moves()
    if(np.random.random() <= epsilon):
        action = np.argmax(np.where(legal_moves > 0,
                    np.random.random((game_count, env.get_num_actions())), -1), axis=1)
    else:
        action = agent.move(state, legal_moves)
    next_state, reward, done, info, next_legal_moves = env.step(action)
    # info contains time, food, length, termination_reason and cumul_rewards
    agent.add_to_buffer(state, action, reward, next_state, done, next_legal_moves)
    state = next_state.copy()
agent.train_agent(batch_size=32) # perform one step of gradient descent
agent.update_target_net() # update the target network
```

## Usage
The code runs in the conda environment of the course, [completeEnv.yaml](completeEnv.yaml) (Python 3.7, PyTorch 1.12),
and in newer environments (tested with Python 3.14, PyTorch 2.14, see [requirements.txt](requirements.txt)).
```bash
conda env create -f completeEnv.yaml   # creates the environment uitnn
conda activate uitnn
python training.py            # trains v17.1, logs to model_logs/v17.1.csv, saves models/v17.1/model_*.pt
python comparison_plots.py    # training curve -> images/model_logs_v17.1.png
python game_visualization.py  # sample game gifs -> images/ (uses ffmpeg to compress the gifs if available)
```

## Training
The agent is trained for 200,000 iterations. In every iteration 128 games are played in parallel for one step
each (epsilon greedy, epsilon decays from 1 to 0.01), the transitions are added to a replay buffer of 80,000
states and the network takes one gradient step on a batch of 64 with the Huber loss and RMSprop (lr 0.0005).
The target network is updated every 500 iterations. Rewards are +1 for food and -1 for dying. The full
configuration is in [model_versions.json](model_versions.json).

The curve shows the mean snake length of 8 greedy evaluation games, logged every 500 iterations, for this
PyTorch implementation and for the original TensorFlow implementation of the same model version.
![Training curve](images/model_logs_v17.1.png "Training curve v17.1")

The final model is the checkpoint at iteration 175000, which ate the most food on average when the checkpoints from iteration 100,000 onwards were compared over 256 greedy games each (the 8 evaluation games in the log are too noisy to pick a model). It averages 19.8 food per game on the training boards, against 17.5 for the original TensorFlow model (iteration 163,500) evaluated the same way.

## Environment with Obstacles
40,000 10x10 boards are randomly generated with 8 cells as obstacles, while ensuring that the snake always has
a path to navigate through the board. The code for the same can be located at : [obstacles_board_generator.py](obstacles_board_generator.py)<br>

Performance of the final agent over 1,024 greedy games per board type (food eaten per game, max time 998 steps):

| Board | Mean food | Median food | Max food | Ended by hitting wall/obstacle | Ended by hitting itself | Ended by time limit (looping) |
|-------|-----------|-------------|----------|---------------------|---------------|------------------------|
| Training boards (8 obstacles) | 19.8 | 21 | 38 | 38.1% | 48.9% | 13.0% |
| Out of sample boards (8 obstacles) | 20.6 | 22 | 37 | 37.8% | 50.5% | 11.7% |
| Empty board | 27.1 | 28 | 42 | 17.9% | 80.6% | 1.6% |
| Board with 14 obstacles | 13.4 | 14 | 34 | 42.5% | 30.8% | 26.8% |

The learned policy generalizes to boards it has not seen during training and to the empty board, and still
works on a board with more obstacles, although it gets stuck in a loop more often there.

Sample games from the trained [agent](models/v17.1/model_175000.pt) on out of sample boards<br>
<img width="400" height="400" src="images/game_visual_v17.1_175000_oos_0.gif" alt="model v17.1 agent"><img width="400" height="400" src="images/game_visual_v17.1_175000_oos_1.gif" alt="model v17.1 agent"><br>

Sample game from the trained [agent](models/v17.1/model_175000.pt) on empty board<br>
<img width="400" height="400" src="images/game_visual_v17.1_175000_no_ob_0.gif" alt="model v17.1 agent">

Sample game from the trained [agent](models/v17.1/model_175000.pt) on board with more obstacles (14)<br>
<img width="400" height="400" src="images/game_visual_v17.1_175000_14_ob_0.gif" alt="model v17.1 agent">

## Comparison with the original TensorFlow model
This code base was ported from the original TensorFlow implementation of snake-rl to PyTorch. The original v17.1 model
(trained with TensorFlow, iteration 163,500) was evaluated with its weights converted to PyTorch, in exactly the same way as
the PyTorch model: 1,024 greedy games per board type with the same seeds (food eaten per game, and the share of games that ended by looping until the time limit):

| Board | Mean food, PyTorch (175,000) | Mean food, TensorFlow (163,500) | Looping, PyTorch | Looping, TensorFlow |
|-------|------------------------------|---------------------------------|------------------|---------------------|
| Training boards (8 obstacles) | 19.8 | 17.5 | 13.0% | 18.1% |
| Out of sample boards (8 obstacles) | 20.6 | 18.1 | 11.7% | 18.9% |
| Empty board | 27.1 | 24.9 | 1.6% | 0.9% |
| Board with 14 obstacles | 13.4 | 12.5 | 26.8% | 27.8% |

The PyTorch model eats about 2 to 2.6 more food per game on the training, out of sample and empty boards, and about 1 more on the
board with 14 obstacles. Both are single training runs, so this shows that the PyTorch port trains at least as well as the
original rather than that it trains better in general. The training curves of both runs are compared in the [Training](#training) section.
The original TensorFlow weights and code are not part of this repository.
