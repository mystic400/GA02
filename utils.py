# some utility functions for the project
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.animation as animation
import numpy as np
import os
import shutil
import subprocess

def play_game2(env, agent, n_actions, n_games=100, epsilon=0.01, record=True,
               reset_seed=False, frame_mode=False, total_frames=10,
               total_games=None, stateful=False):
    '''
    function to play some games with the parallel numpy env (SnakeNumpy)
    and return the total rewards, lengths and games played,
    has reset seed option to keep the board exactly same every time
    if epsilon is being used, it should be between 0 to 1

    Parameters
    ----------
    env : Environment Object
    agent : Agent object
        interacts with env
    n_actions : int
        count of actions
    n_games : int, optional
        Games to run in parallel
    epsilon : float, optional
        for epsilon greedy policy, value < 0 means
        no epsilon, and > 0 means always random policy
    record : bool, optional
        whether to add frames to agent buffer
    reset_seed : bool, optional
        whether to reset numpy seed every time
    frame_mode : bool, optional
        whether to run parallel env based on count of frames or count of games
    total_frames : int, optional
        if running frame mode, total frames to process before stopping
    total_games : int, optional
        if running frame mode and this is not None, use the value to determine
        when to end, depending on total games played till the point
    stateful : bool, optional
        whether to preserve env state and not reset to beginning

    Returns
    -------
    rewards : np array
        contains total reward values across n_games, only useful
        when not using the frame_mode, otherwise values across multiple
        games, and may be incomplete
    lengths : int
        total sum of snake lengths across games that have terminated, not
        useful in stateful as env could be running from some intermediate state
    games : int
        total no of games that have terminated, not useful in stateful as
        env could be running from some intermediate state
    '''
    rewards = 0 # to keep track of total reward across games
    lengths = 0 # to keep track of total length across all games
    if(reset_seed):
        np.random.seed(42)
    s = env.reset(stateful)
    # this done is just for first run of the while loop
    done = np.zeros((1,), dtype=np.uint8)
    frames, games = 0, 0

    '''3 conditions to check,
    1) if not using frame mode then all games should not have ended
    2) if using frame mode and total games is not provided, then fames
       playes should be less than total frames asked for
    3) if using frame mode and total games is provded, then total games
       playes < total games asked for
    '''
    while(not frame_mode and not done.all()) or \
         (frame_mode and total_games is None and frames < total_frames) or\
         (frame_mode and total_games is not None and games < total_games):
        legal_moves = env.get_legal_moves()
        if(np.random.random() <= epsilon):
            # use epsilon greedy policy to get next action
            action = np.argmax(np.where(legal_moves>0,
                        np.random.random((n_games, n_actions)),-1), axis=1)
        else:
            # get action with best q value
            action = agent.move(s, legal_moves)
        # take 1 step in env across all games
        next_s, reward, done, info, next_legal_moves = env.step(action)

        if(record):
            agent.add_to_buffer(s, action, reward, next_s, done,
                                next_legal_moves)
        s = next_s.copy()
        rewards += np.dot(done, info['cumul_rewards'])
        frames += n_games
        games += int(done.sum())
        # get only lengths where game ended
        lengths += np.dot(done, info['length'])

    # since not frame mode, calculate lenghts at the end to avoid
    # double counting
    if(not frame_mode):
        lengths = np.dot(done, info['length'])
        rewards = np.dot(done, info['cumul_rewards'])

    return rewards, lengths, games

def visualize_game(env, agent, path='images/game_visual.png', debug=False,
                    animate=False, fps=10):
    '''
    play one game greedily with the agent (single game env Snake) and plot it,
    each frame shows the board with the time, score and the Q values of the
    4 actions in the title

    Parameters
    ----------
    env : Snake
        single game environment
    agent : DeepQLearningAgent
    path : str, optional
        output file, .gif or .mp4 when animate is True, image otherwise
    debug : bool, optional
        print the step by step details
    animate : bool, optional
        save an animation instead of a grid of all the frames
    fps : int, optional
        frames per second of the animation

    Returns
    -------
    time : int
        total time steps the game lasted
    score : int
        food eaten in the game
    '''
    print('Starting Visualization')
    game_images = []
    qvalues = []
    food_count = []
    color_map = {0: 'lightgray', 1: 'g', 2: 'lightgreen', 3: 'r', 4: 'darkgray'}
    s = env.reset()
    board_size = env.get_board_size()
    game_images.append([s[:,:,0], 0])
    done = 0
    while(not done):
        # print('frame no ', len(game_images))
        legal_moves = env.get_legal_moves()
        a = agent.move(s, legal_moves)
        next_s, r, done, info, _ = env.step(a)
        qvalues.append(agent._get_model_outputs(s)[0])
        food_count.append(info['food'])
        game_images.append([next_s[:,:,0], info['time']])
        s = next_s.copy()
        if(debug):
            print(info['time'], qvalues[-1], a, r, info['food'], done, legal_moves)
    qvalues.append([0] * env.get_num_actions())
    food_count.append(food_count[-1])
    print('Game ran for {:d} frames'.format(len(game_images)))
    # append a few static frames in the end for pause effect
    for _ in range(5):
        qvalues.append(qvalues[-1])
        food_count.append(food_count[-1])
        game_images.append(game_images[-1])
    # plot the game
    if(animate):
        fig, axs = plt.subplots(1, 1,
                        figsize=(board_size//2 + 1,board_size//2 + 1))
        anim = animation.FuncAnimation(fig, anim_frames_func,
                              frames=game_images,
                              blit=False, interval=10,
                              repeat=True, init_func=None,
                              fargs=(axs, color_map, food_count, qvalues))
        if(path.endswith('.gif')):
            anim.save(path, writer=animation.PillowWriter(fps=fps))
            if(shutil.which('ffmpeg') is not None):
                # matplotlib gifs are large, recompress with a small optimized
                # palette and only the changed regions per frame (~3x smaller)
                tmp = path[:-4] + '_tmp.gif'
                subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', path, '-vf',
                    'split[s0][s1];[s0]palettegen=max_colors=32:stats_mode=diff[p];'
                    '[s1][p]paletteuse=diff_mode=rectangle', tmp], check=True)
                os.replace(tmp, path)
        else:
            anim.save(path, writer=animation.writers['ffmpeg'](fps=fps, bitrate=1800))
    else:
        ncols = 5
        nrows = len(game_images)//ncols + (1 if len(game_images)%ncols > 0 else 0)
        fig, axs = plt.subplots(nrows, ncols,
                    figsize=(board_size*ncols, board_size*nrows), squeeze=False)
        for i in range(nrows):
            for j in range(ncols):
                idx = i*ncols+j
                if(idx < len(game_images)):
                    # plot the individual small squares in the frame
                    axs[i, j] = anim_frames_func(game_images[idx], axs[i, j],
                                    color_map, food_count, qvalues)
                else:
                    fig.delaxes(axs[i, j])
        fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    return game_images[-1][1], food_count[-1]

# some functions for matplotlib animation
def anim_frames_func(board_time, axs, color_map, food_count, qvalues):
    ''' use the board to prepare the actual game grid '''
    axs.clear()
    board, time = board_time
    board_size = board.shape[0]
    half_width = 1.0/(2*board_size)
    delta = 0.025*2*half_width
    half_width-=delta
    for i in range(board_size):
        for j in range(board_size):
            rect = Rectangle(((half_width+delta)*(2*j)+delta, (half_width+delta)*(2*(board_size-1-i))+delta),
                            width=2*half_width, height=2*half_width,
                            color=color_map[board[i, j]])
            axs.add_patch(rect)
    # axs[i][j].imshow(game_images[index], cmap='gray')
    title = 'time:{:d}, score:{:d}\n{:.2f} {:.2f} {:.2f} {:.2f}'.\
                format(time, food_count[time], *qvalues[time])
    axs.set_title(title)
    plt.tight_layout()
    return axs
