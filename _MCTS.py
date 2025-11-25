# -*- coding: utf-8 -*-
import math
import os
import time
import numpy as np
import copy
from ScheduleGame_ import MAX_STEP

# from anytree import Node, RenderTree
# from anytree.exporter import DotExporter

INF = float("-inf")
os.environ["PATH"] += os.pathsep + 'C:/Program Files/Graphviz/bin/'


def softmax(x):
    probs = np.exp(x - np.max(x))
    probs /= np.sum(probs)
    return probs


class TreeNode(object):
    """A node in the MCTS tree.
    Each node keeps track of its own value Q, prior probability P, and
    its visit-count-adjusted prior score u.
    """

    def __init__(self, parent, prior_p):
        self._parent = parent
        self._children = {}  # a map from action to TreeNode
        self._n_visits = 0
        self._Q = 0
        self._u = 0
        self._P = prior_p
        self.lamda = 0
        self.c_base = 1000
        self.height = 0
        # if self._parent is None:
        #     self._viz_node = Node(self._P)
        # else:
        #     self._viz_node = Node(self._P, parent=parent._viz_node)

    def _display(self):
        return
        # DotExporter(self._viz_node).to_picture('a.png')

        # DotExporter(self._viz_node).to_dotfile('viz.dot')

        # from graphviz import Source
        # Source.from_file('viz.dot')
        # from graphviz import render
        # render('dot', 'png', 'udo.dot')
        #
        # import pydot
        # (graph,) = pydot.graph_from_dot_file('udo.dot')
        # graph.write_png('somefile.png')

    def __tree_height(self, tree, h=0):
        for node in tree:
            if len(node._children) > 0:
                self.__tree_height(list(node._children.values()), h + 1)
            else:
                if self.height < h:
                    self.height = h
        return self.height

    def get_height(self):
        if len(self._children) > 0:
            return self.__tree_height(list(self._children.values()), 1)
        else:
            return 0

    def expand(self, action_priors):
        """Expand tree by creating new children.
        action_priors: a list of tuples of actions and their prior probability
            according to the policy function.
        """

        for i in range(len(action_priors)):
            if action_priors[i] != 0 and (i not in self._children):
                self._children[i] = TreeNode(self, action_priors[i])

    def select(self, c_puct):
        """Select action among children that gives maximum action value Q
        plus bonus u(P).
        Return: A tuple of (action, next_node)
        """
        return max(self._children.items(),
                   key=lambda act_node: act_node[1].get_value(c_puct))

    def update(self, leaf_value):
        """Update node values from leaf evaluation.
        leaf_value: the value of subtree evaluation from the current player's
            perspective.
        """
        # Count visit.
        self._n_visits += 1
        # Update Q, a running average of values for all visits.
        # self._Q += 1.0 * (leaf_value - self._Q) / self._n_visits
        self._Q += leaf_value

    def update_recursive(self, leaf_value):
        """Like a call to update(), but applied recursively for all ancestors.
        """
        # If it is not root, this node's parent should be updated first.
        if self._parent:
            self._parent.update_recursive(leaf_value)
        self.update(leaf_value)

    def get_value(self, c_puct):
        """Calculate and return the value for this node.
        It is a combination of leaf evaluations Q, and this node's prior
        adjusted for its visit count, u.
        c_puct: a number in (0, inf) controlling the relative impact of
            value Q, and prior probability P, on this node's score.
        """
        epsilon = 1e-8
        # self.lamda = (c_puct+math.log(1+(1+self._parent._n_visits)/self.c_base)) * (np.sqrt(self._parent._n_visits) / (1 + self._n_visits))
        # self._u = self._P * self.lamda

        self._u = (c_puct * self._P * np.sqrt(self._parent._n_visits) / (1 + self._n_visits))
        v = self._Q/(self._n_visits+epsilon) + self._u

        return v

    def is_leaf(self):
        """Check if leaf node (i.e. no nodes below this have been expanded)."""
        return self._children == {}

    def is_root(self):
        return self._parent is None


class MCTS(object):
    """An implementation of Monte Carlo Tree Search."""

    def __init__(self, game, nnet_wrap, c_puct, n_playout):
        """
        policy_value_fn: a function that takes in a board state and outputs
            a list of (action, probability) tuples and also a score in [-1, 1]
            (i.e. the expected value of the end game score from the current
            player's perspective) for the current player.
        c_puct: a number in (0, inf) that controls how quickly exploration
            converges to the maximum-value policy. A higher value means
            relying on the prior more.
        """
        self._root = TreeNode(None, 1.0)
        self.game = game
        self._nnet_wrap = nnet_wrap
  
        self._c_puct = c_puct
        self._n_playout = n_playout
        self._max_depth = MAX_STEP

    def _playout(self,n,game_indx, board):
        """Run a single playout from the root to the leaf, getting a value at
        the leaf and propagating it back through its parents.
        board is modified in-place, so a copy must be provided.
        """
        node = self._root
        path_depth = 0
        while not node.is_leaf() and path_depth<self._max_depth:
            # Greedily select next move.
            action, node = node.select(self._c_puct)
            board, _ = self.game.getNextState(board, self.game.get_last_sloved_boad(),action, reasoning=True)
            path_depth+=1

        # Evaluate the leaf using a network which outputs a list of
        # (action, probability) tuples p and also a score v in [-1, 1]
        # for the current player.
        # with open('./log.txt', "a") as file:
        #     file.write(f'board:{game_indx},rollout:{n},depth:{path_depth}\n')
 
        action_probs, leaf_value = self._nnet_wrap.predict(board,self.game.get_last_sloved_boad())
        if node._parent == None:

            noise_action_prob = self.add_dirichlet_noise(action_probs)
            action_probs = noise_action_prob
        # p = np.squeeze(action_probs.numpy())
        # p1 = action_probs.squeeze()
        # e = np.sum(action_probs.numpy())
        # Check for end of game.
        res = self.game.getGameEnded(board,self.game.get_last_sloved_boad())
        # game not end with 0 rewards
        if res == 0 and path_depth<self._max_depth:
            node.expand(action_probs)
        else:
            # if res ==0:
            #     leaf_value = -1
            if res!= 0:
                leaf_value = res

        # Update value and visit count of nodes in this traversal.
        node.update_recursive(leaf_value)

    def get_move_probs(self, game_indx,board, step):
        """Run all playouts sequentially and return the available actions and
        their corresponding probabilities.
        state: the current game state
        temp: temperature parameter in (0, 1] controls the level of exploration
        """
        if step <1:
            temp_ = 0.99
        else:
            temp_ = 0.01
        # temp_ = 1 * ((1e-3 / 1) ** (i / 150))

        for n in range(self._n_playout):
            # start = time.time()
            board_copy = copy.deepcopy(board)
            self._playout(n,game_indx,board_copy)
            # stop = time.time()
            # print('play_out_', n, '_time_:', (stop - start) * 1000)

        # calc the move probabilities based on visit counts at the root node
        act_visits = [(act, node._n_visits)
                      for act, node in self._root._children.items()]
 
        acts, visits = zip(*act_visits)
        act_probs = softmax(1.0 / temp_ * np.log(np.array(visits) + 1e-10))
        # _act_probs = softmax(visits)
        # self._root._display()
        # h = self._root.get_height()
        # n = self._root.no_of_nodes()

        return acts, visits,act_probs

    def rest_tree(self):
        self._root = TreeNode(None, 1.0)
        # if last_move in self._root._children:
        #     self._root = self._root._children[last_move]
        #     self._root._parent = None
        # else:
        #     self._root = TreeNode(None, 1.0)

    def __str__(self):
        return "MCTS"
    
    def add_dirichlet_noise(self,policy, alpha=0.3, epsilon=0.35):
        """
        Add Dirichlet noise to the original policy.

        Args:
        - policy (list): The original policy output from the network.
        - alpha (float): Dirichlet noise parameter.
        - epsilon (float): The weight for the noise in the final mixed policy.

        Returns:
        - A new policy with Dirichlet noise added.
        """
        valid_moves_indices = [i for i, p in enumerate(policy) if p > 0]  # Indices of non-zero probabilities
        num_valid_moves = len(valid_moves_indices)

        # Create a Dirichlet distribution for valid moves
        dirichlet_dist = np.random.dirichlet([alpha] * num_valid_moves)

        # Make a copy of the original policy to modify
        noisy_policy = np.array(policy)

        # Apply the Dirichlet noise only to valid moves
        for idx, noise_val in zip(valid_moves_indices, dirichlet_dist):
            noisy_policy[idx] = (1 - epsilon) * policy[idx] + epsilon * noise_val

        # Re-normalize the policy
        noisy_policy /= noisy_policy.sum()

        return noisy_policy


class MCTSPlayer(object):
    """AI player based on MCTS"""

    def __init__(self, game, nnet_wrap,
                 c_puct, n_playout):
        self.mcts = MCTS(game, nnet_wrap, c_puct, n_playout)

    def set_player_ind(self, p):
        self.player = p

    def reset_player(self):
        self.mcts.rest_tree()

    def get_action_prob(self, game_indx,board,temp,step, return_overall_prob=True):

        # the pi vector returned by MCTS as in the alphaGo Zero paper
        # move_probs = np.zeros(board.width * board.height)

        acts, visits,probs = self.mcts.get_move_probs(game_indx,board,step)
        # acts = np.array(acts)
        # visits = np.array(visits)
        # largest_indices = np.argpartition(visits, -5)[-5:]
        # largest_visits = visits[largest_indices]
        # largest_actions = acts[largest_indices]
        # largest_action_visits_pair = {key: value for key, value in
        #                               zip(largest_actions.tolist(), largest_visits.tolist())}
        # move_probs[list(acts)] = probs

        # add Dirichlet Noise for exploration (needed for
        # self-play training)

        noise_probs = temp * probs + (1-temp) * np.random.dirichlet(0.3 * np.ones(len(probs)))
        move = np.random.choice(acts, p=probs)

        # move = np.random.choice(acts, p=probs)
        # update the root node and reuse the search tree
        self.reset_player()

        if return_overall_prob:

            overall_prob = np.zeros(self.mcts.game.getActionSize(), dtype=float)
            for ind, act in enumerate(acts) :
                overall_prob[act] = probs[ind]
            # overall_prob[move] = 1

            return move, overall_prob
        else:
            return move

    def __str__(self):
        return "MCTS {}".format(self.player)
