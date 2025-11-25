import copy
import math
import os
import sys

import gym
import heapq
from gym import Env
from typing import Tuple

from itertools import product
import numpy as np
import pandas as pd
import pickle
import json
# from sklearn.preprocessing import MinMaxScaler
from src.config import NUM_ACTS, MAX_SPEED, MAX_DISTANCE, STEP, ACTION_POOL, FLAT_ACTION, INF, INVALID

from shapely.geometry import MultiPolygon, Polygon, LineString, Point
from pandas import DataFrame

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.append('..')

from scenarios import b_list, c_dict, INVALID
MAX_STEP = 10
MAX_JUMP = 10
MAX_CROSS_TIME = 200
import bisect

def closest_larger(a, b):
    # Sort a in ascending order
    a.sort()

    result =[INF] * len(a)
    for item in b:
        # Find insertion position
        pos = bisect.bisect_right(a, item)

        # Check if an element larger than item exists
        if pos != len(a):
            # Assign closest larger value from A
            result[pos] = a[pos]

    return result

possible_action = [round(i,3) for i in np.arange(0.1,5,0.1)]


class ScheduleGame:
    """
    This class specifies the base Game class. To define your own game, subclass
    this class and implement the functions below. This works when the game is
    two-player, adversarial and turn-based.

    Use 1 for player1 and -1 for player2.

    See othello/OthelloGame.py for an example implementation.
    """

    observation = {}
    # always select 4 vehicle, and only incompatiable ones are registerd.
    # {'vehicle_1':'f1.1'}
    vehicleMap = {}
    # {'vehicle_1':[(0,-10),(0,-5),(0,5),(0,10)]}
    waypointMap = {}
    # {'vehicle_1':[(0,-5),(0,5)]}
    collisionMap = {}
    _init_observation = {}
    valid_moves = []
    action_list = []

    def __init__(self, initial_board, previous_board, collisionRouteMap, platoon_list, max_time):

        self._init_observation = initial_board
        self._last_solved_board = previous_board

        self.observation = initial_board
        # print(id(self._init_observation))
        r = len(initial_board)
        c = len(initial_board[0])
        c_ = 3
        d = 2
        self.observation_space = gym.spaces.Box(low=0, high=30, shape=(r, c, d))
        # self.action_space = gym.spaces.MultiDiscrete([r, c_, 2*r*c_*2])
        # self.action_space = gym.spaces.MultiDiscrete([r, c_,MAX_JUMP])
        # self.action_space = gym.spaces.MultiDiscrete([r, c_])
        # self.action_space = gym.spaces.MultiDiscrete([r, c])
        self.action_space = gym.spaces.MultiDiscrete([r, c,MAX_JUMP])
       

        self.collisionRouteMap = collisionRouteMap
        self.platoon_list = platoon_list
        self.max_time = max_time
       
        self.valid_moves = []
        self.actual_step = 0

    def get_observation(self):
        return self.observation

    def getInitBoard(self):
        """
        Returns:
            startBoard: a representation of the board (ideally this is the form
                        that will be the input to your neural network)
        """       
        self.actual_step = 0
        return copy.deepcopy(self._init_observation)
    
    def reset(self):
        self.actual_step = 0
        return copy.deepcopy(self._init_observation)

    def get_flat_board(self, board):
        return gym.spaces.flatten(self.observation_space, board)

    def getBoardSize(self):
        """
        Returns:
            (x,y): a tuple of board dimensions
        """

        return self.observation_space.shape

    def getActionSize(self):
        """
        Returns:
            actionSize: number of all possible actions
        """
        return np.prod(self.action_space.nvec)
    
    def getMaxStep(self):
        return MAX_STEP
    
    def set_last_solved_board(self,board):
        self._last_solved_board = board

    def get_last_sloved_boad(self):
        return self._last_solved_board  
    

    def getValidMoves_(self, board, previous_board):
        valid_moves = [] # Initialize valid_moves as an empty numpy array
        for r in board:
            count  =0
            for c in r:
                if c[0] != INVALID: 
                    for _ in range(MAX_JUMP):
                        valid_moves.append(0)
                else:
                    for _ in range(MAX_JUMP):
                        valid_moves.append(INF)
        # if len(valid_moves)<self.getActionSize():
        #     for _ in range(self.getActionSize() - len(valid_moves)):
        #         valid_moves.append(INF)
        return np.array(valid_moves)

    def get_action_list(self, board,previous_board):
        action_list = []
        for p,r in enumerate(board) :
            count  =0
            for ind, c in enumerate(r):
                if c[0] != INVALID:
                    collision_point_name = b_list[ind]
                    for i in range(MAX_JUMP):
                        action_list.append([p, collision_point_name,i])
                else:
                    for i in range(MAX_JUMP):
                        action_list.append([INF, INF,INF])
        # if len(action_list)<self.getActionSize():
        #     for _ in range(self.getActionSize() - len(action_list)):
        #         action_list.append([INF, INF,INF])
        return action_list

    def move(self, board,previous_board, action):

        current_anchors = self.count_anchors(board)
        previous_anchors = self.count_anchors(previous_board)
        anchors = list(set(current_anchors)|set(previous_anchors))
        anchors.sort()
        
        p = action[0]
        p_obj = self.get_platoon_object_by_id(p)
        lane_id = p_obj.get_lane_id()

        b = b_list.index(action[1])
        delt_t = (1+float(action[2]))*0.5

        start_anchor = board[p][b][0]
       
        next_anchor = anchors[anchors.index(start_anchor)+1]
        delta_t = next_anchor - start_anchor
        # delt_t = delta_t
   

        cas = board[p]
        temp1 = self.collisionRouteMap[lane_id]
        temp2 = b_list[b]
        temp3 = temp1.index(temp2)
        for i in temp1[temp3:]:
            if board[p][b_list.index(i)][0] != INVALID:
                board[p][b_list.index(i)][0] = round((board[p][b_list.index(i)][0]+ delt_t), 2)
                board[p][b_list.index(i)][1] = round((board[p][b_list.index(i)][1]+ delt_t), 2)

        board = self.recalcuate_trajectory(b_list, board, p, temp1, temp3, delt_t)
        ins_r = (- 0.8*(delt_t / self.max_time)-0.2*(anchors[-1]/ self.max_time))/100
        return board, ins_r

    # def getValidMoves_(self, board, previous_board):

    #     current_anchors = self.count_anchors(board)
    #     previous_anchors = self.count_anchors(previous_board)
    #     anchors = list(set(current_anchors)|set(previous_anchors))
    #     anchors.sort()

    #     num_row = len(board)
    #     num_col = 3
    #     valid_moves = np.array([])  # Initialize valid_moves as an empty numpy array
    #     for r in board:
    #         count  =0
    #         for c in r:
    #             if c[0] != INVALID:
    #                 valid_step_start = anchors.index(c[1]) + 1
    #                 valid_step_end = len(anchors)
    #                 jumps = min(valid_step_end-valid_step_start,MAX_JUMP)
    #                 vali = np.zeros(jumps)
    #                 if len(vali)<MAX_JUMP:
    #                     margin = np.zeros(MAX_JUMP - len(vali))
    #                     margin.fill(INF)
    #                     vali = np.concatenate((vali, margin))
    #                 valid_moves = np.concatenate((valid_moves, vali))  # Append vali to valid_moves
                    

    #     if len(valid_moves)<self.getActionSize():
    #         margin = np.zeros(self.getActionSize() - len(valid_moves))
    #         margin.fill(INF)
    #         valid_moves = np.concatenate((valid_moves, margin))  # Append margin to valid_moves
    #     return valid_moves

    # def get_action_list(self, board,previous_board):
        
    #     p_len = len(board)
    #     action_list = []

    #     for p in range(0, p_len):
    #         for i,b in enumerate(board[p]) :
    #             if b[0]!=INVALID:
    #                 collision_point_name = b_list[i]
    #                 for jump in range(1,MAX_JUMP+1,1):
    #                     action_list.append([p, collision_point_name,jump])

    #     if len(action_list)<self.getActionSize():
    #         for _ in range(self.getActionSize()-len(action_list)):
    #             action_list.append([INF, INF,INF])

    #     return action_list
        
    #         current_anchors = self.count_anchors(board)
    #         previous_anchors = self.count_anchors(previous_board)
    #         anchors = list(set(current_anchors)|set(previous_anchors))
    #         anchors.sort()

    #         num_row = len(board)
    #         num_col = 3
    #         valid_moves = np.array([])
    #         action_list = [] # Initialize valid_moves as an empty numpy array
    #         for p,r in enumerate(board) :
    #             count  =0
    #             for ind, c in enumerate(r):
    #                 if c[0] != INVALID:
    #                     collision_point_name = b_list[ind]
    #                     valid_step_start = anchors.index(c[1]) + 1
    #                     valid_step_end = len(anchors)
    #                     jumps = min(valid_step_end-valid_step_start,MAX_JUMP)
    #                     vali = np.zeros(jumps)
    #                     if len(vali)<MAX_JUMP:
    #                         margin = np.zeros(MAX_JUMP - len(vali))
    #                         margin.fill(INF)
    #                         vali = np.concatenate((vali, margin))
                    
    #                     for i in range(len(vali)):
    #                         if vali[i] != INF:
                                
    #                             action_list.append([p, collision_point_name,i+1])
    #                         else:
    #                             action_list.append([INF, INF,INF])
    #                     a =1



                        




    # def _move(self, board,previous_board, action):
    #     p = action[0]
    #     p_obj = self.get_platoon_object_by_id(p)
    #     lane_id = p_obj.get_lane_id()

    #     b = b_list.index(action[1])

    #     # delt_t = float(action[2])

    #     b_target_index = int(action[2])
    #     current_anchors = self.count_anchors(board)
    #     previous_anchors = self.count_anchors(previous_board)
    #     anchors = list(set(current_anchors)|set(previous_anchors))
    #     anchors.sort()
    #     start_anchor = board[p][b][1]
       
    #     next_anchor = anchors[anchors.index(start_anchor)+b_target_index]
    #     delt_t = next_anchor - start_anchor

       
    #     if delt_t < 0:
    #         a = 1
    #     if delt_t == 0:
    #         return board
    #     else:
    #         cas = board[p]
    #         temp1 = self.collisionRouteMap[lane_id]
    #         temp2 = b_list[b]
    #         temp3 = temp1.index(temp2)
    #         for i in temp1[temp3:]:
    #             v = cas[b_list.index(i)]
    #             if v[0] != INVALID:
    #                 v[1] += delt_t
    #                 v[2] += delt_t

    #         board = self.recalcuate_trajectory(b_list, board, p, temp1, temp3, delt_t)
    #         ins_r = - (delt_t / self.max_time)/100
    #         return board, ins_r

            
    def get_platoon_object_by_id(self, id):
        for lane in self.platoon_list:
            for p in lane:
                if p.get_id() == id:
                    return p
        return None


    # def get_action_list(self, board):
    
    #     p_len = len(board)
    #     action_list = []

    #     for p in range(0, p_len):
    #         for i,b in enumerate(board[p]) :
    #             if b[0]!=INVALID:
    #                 collision_point_name = b_list[i]
    #                 for s in range(0, 2 * p_len * 3*2):
    #                     action_list.append([p, collision_point_name, s])

    #     return action_list

    
    

    def count_anchors(self, board):
        l = []
        for r in board:
            for c in r:
                if c[0] != INVALID:
                    l.append(c[0])
                    l.append(c[1])
        _l = list(set(l))
        _l.sort()
        return _l

    def recalcuate_trajectory(self, b_list, board, p, collisionRoute, fore_block_start, delt_t):
        # board_p = board[p]
        for i in reversed(collisionRoute[:fore_block_start]):
            next = collisionRoute[collisionRoute.index(i) + 1]
            # start = board[p][b_list.index(next)][1]
            # v = board[p][b_list.index(i)]
            # if v[0] != INVALID:
            #     v[1] += delt_t / 2
            #     v[2] += delt_t
           
            if board[p][b_list.index(i)][0] != INVALID:
                board[p][b_list.index(i)][0] = round((board[p][b_list.index(i)][0]+ delt_t/2), 2)
                board[p][b_list.index(i)][1] = round((board[p][b_list.index(i)][1]+ delt_t), 2)

        return board

    

    def getNextState(self, board, previous_board,action, reasoning):
        """
        Input:
            board: current board
            player: current player (1 or -1)
            action: action taken by current player

        Returns:
            nextBoard: board after applying action
            nextPlayer: player who plays in the next turn (should be -player)
        """
        # representation board executes the action
        index = 0

        decode_action = self.get_action_list(board,previous_board)[action]
        b = copy.deepcopy(board)
        # b = board

        if reasoning:
            b, ins_r = self.move(b,previous_board, decode_action)
            return b, ins_r
        # SUMO engine executes the action then return a new board of next step
        else:

            b, ins_r = self.move(b,previous_board, decode_action)
            self.actual_step+=1
            return b, ins_r


    def step(self,state,overleft,action):
        index = 0

        decode_action = self.get_action_list(state,overleft)[action]
        b = copy.deepcopy(state)
        self.actual_step+=1
        state_, r = self.move(b,overleft, decode_action)
        final_reward = self.getGameEnded(state_,overleft)
        if final_reward != 0:
            done = 1
            r = final_reward
        else:
            
            done = 0

        return state_, r, done, {}



    def getGameEnded(self, board,previous_board):
        """
        Input:
            board: current board
            player: current player (1 or -1)

        Returns:
            r: 0 if game has not ended. 1 if player won, -1 if player lost,
               small non-zero value for draw.
               
        """
        
        cross_time = self.count_anchors(board)[-1]   
        if cross_time > self.max_time or self.actual_step>MAX_STEP:
            return -1
        
        if (not self.is_collide(board,previous_board)) and self.arrvial_sequence(board):
            w1 = 0.1
            w2 = 1-w1
            return (w1*(1- cross_time/self.max_time)+w2*(1-self.actual_step/MAX_STEP)) 
            # return 1
        else:
            return 0

    def arrvial_sequence(self, board):
        for lane in self.platoon_list:
            for p in lane:
                if p.get_next_platoon():
                    lane_id = p.get_lane_id()
                    p_id = p.get_id()
                    next_id = p.get_next_platoon().get_id()
                    for ca in self.collisionRouteMap[lane_id]:
                        c = b_list.index(ca)
                        r1 = int(p_id)
                        r2 = int(next_id)
                        if board[r2][c][0] - board[r1][c][0] <= (p.slot_size - 2) / p.get_speed():
                            return False
        return True

    def is_collide(self, board,previous_board):
        df1 = pd.DataFrame(board)
        df2 = pd.DataFrame(previous_board)

        df_combined = pd.concat([df1, df2], ignore_index=True)

        for index in df_combined.columns:
            row = df_combined[index]
            r = list(row)
            r_list = sorted(r, key=lambda r: r[1])
            for i in range(0, len(r_list) - 1):
                if r_list[i + 1][0] < r_list[i][1]:
                    return True
        return False

    def getCanonicalForm(self, board):
        """
        Input:
            board: current board
            player: current player (1 or -1)

        Returns:
            canonicalBoard: returns canonical form of board. The canonical form
                            should be independent of player. For e.g. in chess,
                            the canonical form can be chosen to be from the pov
                            of white. When the player is white, we can return
                            board as is. When the player is black, we can invert
                            the colors and return the board.
        """

        return copy.deepcopy(board)

    def getSymmetries(self, board, pi):
        """
        Input:
            board: current board
            pi: policy vector of size self.getActionSize()

        Returns:
            symmForms: a list of [(board,pi)] where each tuple is a symmetrical
                       form of the board and the corresponding pi vector. This
                       is used when training the neural network from examples.
        """
        pass

    def stringRepresentation(self, board):
        """
        Input:
            board: current board

        Returns:
            boardString: a quick conversion of board to a string format.
                         Required by MCTS for hashing.
        """
        return json.dumps(board)
    


    def visisal_board(self,policy, board,prev_board,board_id, step=0, save=False):

        ##### LEGENDS #####
        # board = self.getInitBoard()
        anchors = self.count_anchors(board)

        c_list = list(c_dict.keys())
        legend_elements = [Patch(facecolor=c_dict[i], label=i) for i in c_dict]

        cur_df = DataFrame(board)
        cur_df.fillna(0, inplace=True)

        prev_df = DataFrame(prev_board)
        prev_df.fillna(0, inplace=True)

        df = pd.concat([cur_df, prev_df], ignore_index=True)


        col = df.columns.values.tolist()
        row = df.index.values.tolist()

        fig, ax = plt.subplots(1, figsize=(16, 2),dpi=80)
        for r in row:
            p = r
            for c in col:
                a = df.loc[r, c]
                if a[0] != INVALID:
                    ax.barh(p, a[2] - a[1], left=a[1], color=c_dict[c_list[c]], height=0.2)
                    p = p - 0.3
        # plt.legend(handles=legend_elements)
        # plt.xlim(0, anchors[len(anchors) - 1] + 5)
        plt.xlim(0, 25)  # Fix the x-axis from 0 to 25
        plt.xticks(range(0, 26, 1))  # Set step size to 1
        plt.yticks(row)
        plt.xlabel("time/second")
        plt.ylabel("platoon id")
        if save:


            folder_path = f'./results/win{policy}/'
            file_name = f'_board_' + str(board_id)+'_state_' + str(step) + '.png'
            path = os.path.join(folder_path, file_name)

            # Check if the folder exists. If not, create it.
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
                
            plt.savefig(path)
            plt.cla()
            plt.close()
        else:
            plt.show()
            plt.close()
            a = 1
