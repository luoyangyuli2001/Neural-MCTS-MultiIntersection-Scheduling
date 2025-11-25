import os
import sys
from itertools import product
from typing import List, Tuple

import numpy as np

sys.path.append('../..')

PARENT_ROOT = 'D:/MARL_SUMO/20230327MCTS/Trajectory_planning_torch/'

# specifically choose TF cpu if needed. This will have no effect if GPU is not present
USE_TF_CPU = False

# helper path so model weights are imported and exported correctly when transferring project
PATH = os.path.dirname(os.path.realpath(__file__))

# Show initial TF configuration when TF is getting initialized
SHOW_TENSORFLOW_GPU = True

# Show initial Pygame welcome message when Pygame is getting initialized
SHOW_PYGAME_WELCOME = False

# If keras should output while fitting data
VERBOSE_MODEL_FIT = 0

# Maximum number of fps Pygame will render game at. Only relevant when running with verbose > 3
FPS = 1000
MAX_SPEED = 15
MAX_DISTANCE = 500

# Duration of each step, unit second
STEP = 0.1
R = 1
# speed change per second
INVALID = -1
INTER_SLOT_GAP = 5
INF = float("-inf")
ACTION_POOL = [[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4],
               [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4],
               [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4],
               [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]]
FLAT_ACTION = list(product(ACTION_POOL[0], ACTION_POOL[1], ACTION_POOL[2], ACTION_POOL[3]))
# Count of all actions
NUM_ACTS = len(ACTION_POOL[0])


class Configuration:
    class _NNetArgs:
        def __init__(self,
                     lr,
                     dropout,
                     epochs,
                     batch_size,
                     cuda,
                     num_channels):
            self.lr = lr  # learning rate
            self.dropout = dropout
            self.epochs = epochs  # times training examples are iterated through learning process
            self.batch_size = batch_size  # how many train examples are taken together for learning
            self.cuda = cuda  # this is only relevant when using TF GPU
            self.num_channels = num_channels  # used by nnet conv layers

    def __init__(self,
                 lr,
                 dropout,
                 epochs,
                 batch_size,
                 validation_split,
                 validation_freq,
                 cuda,
                 num_channels,
                 num_iters,
                 num_eps,
                 num_jobs,
                 temp_threshold,
                 update_threshold,
                 maxlen_of_queue,
                 num_mcts_sims,
                 n_play_out,

                 cpuct,
                 checkpoint,
                 load_model,
                 load_folder_file,
                 num_iters_for_train_examples_history,
                 save_train_examples,
                 load_train_examples,

                 ):
        self.config_file_pit = ".\\..\\temp\\config_pit.csv"
        self.config_file_learn = ".\\..\\temp\\config_learn.csv"

        self.nnet_args = self._NNetArgs(
            lr=lr,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            cuda=cuda,
            num_channels=num_channels
        )

        self.lr = lr  # learning rate
        self.dropout = dropout
        self.epochs = epochs  # times training examples are iterated through learning process
        self.batch_size = batch_size  # how many train examples are taken together for learning
        self.validation_split = validation_split
        self.validation_freq = validation_freq
        self.cuda = cuda  # this is only relevant when using TF GPU
        self.num_channels = num_channels  # used by nnet conv layers
        self.numIters = num_iters
        self.numEps = num_eps
        self.numJobs = num_jobs
        self.tempThreshold = temp_threshold
        self.updateThreshold = update_threshold
        self.maxlenOfQueue = maxlen_of_queue
        self.numMCTSSims = num_mcts_sims
        self.n_play_out = n_play_out

        self.cpuct = cpuct
        self.checkpoint = checkpoint
        self.load_model = load_model
        self.load_folder_file = load_folder_file
        self.numItersForTrainExamplesHistory = num_iters_for_train_examples_history
        self.save_train_examples = save_train_examples
        self.load_train_examples = load_train_examples
