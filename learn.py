from NeuralNetworks.NNet import NNetWrapper
from Coach_Multiprocess import Coach

import os
import sys
import time
import copy
import torch.nn as nn
from src.config_class import CONFIG
import numpy as np
import random
import math

import gc
from _MCTS import MCTSPlayer
sys.path.append('..')

# from rts.configurations.ConfigWrapper import LearnArgs
# import PPO_discrete.ScheduleGame as ScheduleGame
import ScheduleGame_ as ScheduleGame
from ScheduleGame_ import MAX_CROSS_TIME
from datetime import datetime
from scenarios import generate_board_v2
from collections import defaultdict
# from rts.src.config import grid_size
import json
import torch.multiprocessing as mp
import torch
# torch.set_num_threads(1)
"""
rts/learn.py

Teaches neural network playing of specified game configuration using self play
This configuration needs to be kept seperate, as different nnet and game configs are set
"""

from src.config import NUM_ACTS, MAX_SPEED, MAX_DISTANCE, STEP, ACTION_POOL, FLAT_ACTION, INVALID

from scenarios import collisionRouteMap


os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
evaluation_games_pool = []
fine_tune_examples = defaultdict(list)
root = r'C:\Users\luoya\Desktop\YuCheng-LuoYang'

def test(n, l, lock):
    # time.sleep(1)
    print('start_ep:', n)
    with lock:
        l.append(n)
        # print('ep:', n, len(l))

def count_anchors(board):
    l = []
    for r in board:
        for c in r:
            if c[0] != INVALID:
                l.append(c[0])
                l.append(c[1])
    _l = list(set(l))
    _l.sort()
    return _l
def cut_board(initial_board1,initial_board2, cut_time):
    start_time = count_anchors(initial_board1)[0]
    if cut_time == -1:
        
        lst = count_anchors(initial_board2)
   
        min_val = lst[0]
        max_val = lst[-1]

        # generate list of possible float numbers with step size of 0.5
        possible_values = np.arange(min_val,max_val+0.5,0.2)

        # sample a float from the range
        cut_time = round(np.random.choice(possible_values),2)
    else:
        cut_time = start_time


    trim_board = copy.deepcopy(initial_board2)
    for sublist_2d in trim_board:
        for i, sublist in enumerate(sublist_2d):
            if sublist != [-1, -1]:
                if max(sublist) <= cut_time:
                    sublist_2d[i] = [-1, -1]
                else:
                    sublist_2d[i] = [min(max(val, cut_time), cut_time) if val < cut_time else val for val in sublist[:]]
   
    
    offset = start_time-cut_time
    aglined_trim_board = agline_board(trim_board,offset)
    return start_time,aglined_trim_board
    
def cut_boardv2(his_sche,cut_time,inital_board,cur_lane_ids,initial_board2, previous_entry_time,prev_lane_ids,prev_sche):
    trim_board = copy.deepcopy(initial_board2)
    offsets = {}
    if len(initial_board2)>0:
        for cur_lane_id in cur_lane_ids:
            if cur_lane_id in prev_lane_ids:
                start = count_anchors(prev_sche)[0]
                inital_board_start = count_anchors(inital_board)[0]
                if cut_time+inital_board_start<previous_entry_time+start:
                    
                    offset = previous_entry_time+start-(cut_time+inital_board_start)
                    offsets[cur_lane_id] = offset
                    if offset<0:
                        a =1

            elif cur_lane_id in list(his_sche.keys()):
                prev_same_lane_ent_time = his_sche[cur_lane_id][0]
                start_ = count_anchors(his_sche[cur_lane_id][1])[0]
                inital_board_start = count_anchors(inital_board)[0]
                if cut_time+inital_board_start<prev_same_lane_ent_time+start_:
                    
                    offset = prev_same_lane_ent_time+start_-(cut_time+inital_board_start)
                    offsets[cur_lane_id] = offset
                    if offset<0:
                        a =1


        for sublist_2d in trim_board:
            for i, sublist in enumerate(sublist_2d):
                if sublist != [-1, -1]:
                    if max(sublist)+previous_entry_time <= cut_time:
                        sublist_2d[i] = [-1, -1]
                    else:
                        sublist_2d[i] = [round(min(max(val+previous_entry_time , cut_time), cut_time)-cut_time,2) if val+previous_entry_time  < cut_time else round(val+previous_entry_time-cut_time,2)  for val in sublist[:]]

    return trim_board,offsets

    

def agline_board(initial_board, value):
        lst = copy.deepcopy(initial_board)
        for sublist_2d in lst:
            for i, sublist in enumerate(sublist_2d):
                if sublist[0] != -1:
                    sublist_2d[i] = [round(val + value,2) for val in sublist[:]]
        return lst

def calc_default_reward(initial_board,trim_board):

    left_schedule = 0
    default_schedule = 0
    for row in initial_board:
        left_bound = 999
        upper_bound = 0
        for ca in row:
            if ca[0]!=-1:
                if ca[1]>upper_bound:
                    upper_bound = ca[1]
                if ca[0]<left_bound:
                    left_bound = ca[0]
                default_schedule+=(upper_bound-left_bound)

    left_bound = 999
    upper_bound = 0
    if trim_board:
        for row in trim_board:
            for ca in row:
                if ca[0]!=-1:
                    if ca[1]>upper_bound:
                        upper_bound = ca[1]
                    if ca[0]<left_bound:
                        left_bound = ca[0]
        if left_bound!= 999:
            left_schedule+=(upper_bound-left_bound)
    return default_schedule+left_schedule
    

def create_boards_pool(start_id,end_id,shared_games_pool,busy):
    
    trim_board = []
    for b_id in range(start_id,end_id): 
        with open(f'{root}/results/cboards/board_id_{b_id}_init_seed.txt', 'r') as s:
            seeds = json.load(s)
            # initial_board, platoon_list,_ = generate_board(b_id, r=seeds[0], r_c=seeds[1], r_p=seeds[2], sd=seeds[3], pii=seeds[4], rebuild=True)
            initial_board, platoon_list,_ = generate_board_v2(0,[],rebuild=True,inter_slot_gap = 2)

            temp_id = np.random.randint(1, 100)

            with open(f'{root}/results/sboards/sloved_board_id_{temp_id}_init_seed.txt', 'r') as s:
                seeds = json.load(s)
                # initial_board2, _,_ = generate_board(temp_id, r=seeds[0], r_c=seeds[1], r_p=seeds[2], sd=seeds[3], pii=seeds[4], rebuild=True)
                initial_board2, _,_ =  generate_board_v2(0,[],rebuild=True,inter_slot_gap = 2)
                
                if busy:
                    start_time, trim_board = cut_board(initial_board,initial_board2,cut_time=-1)

                default_time = calc_default_reward(initial_board,trim_board)
                print(f'board_id:{b_id},default_time:{default_time}')
                g = ScheduleGame.ScheduleGame(initial_board,trim_board, collisionRouteMap, platoon_list, MAX_CROSS_TIME)
                if g.getGameEnded(initial_board,trim_board) == 0:
                    shared_games_pool.append(g)
    return shared_games_pool

def compare_models(model1, model2):
    models_differ = 0
    for key_item_1, key_item_2 in zip(model1.nnet.state_dict().items(), model2.nnet.state_dict().items()):
        if torch.equal(key_item_1[1], key_item_2[1]):
            print(f'Params not updated for {key_item_1[0]}')
        else:
            print(f'Params updated for {key_item_1[0]}')
            models_differ += 1
    if models_differ == 0:
        return True
    else:
        return False
    
# # enerate random solved boards
# def generate_solved_boards(shared_games_pool):
#     for b_id in range(1,100):        
#         while True:
#             initial_board, platoon_list,info = generate_board_v2([],rebuild=False)
#             trim_board = []
#             g = ScheduleGame.ScheduleGame(initial_board, trim_board,collisionRouteMap, platoon_list, 30)
#             if g.getGameEnded(initial_board,trim_board) > 0 and (g not in list(shared_games_pool)):
#                 with open(f'{root}/results/sboards/sloved_board_id_'+str(b_id)+'_init_seed.txt', 'w') as f:
#                     json.dump(info, f)
#                 shared_games_pool.append(g)
#                 print(f'platoon_n: {info[-1]}')
#                 break

# # generate random conflict boards
# def generate_conflict_boards(shared_games_pool):
#     for b_id in range(1,500):        
#         while True:
#             initial_board, platoon_list,info = generate_board_v2([],rebuild=False)
#             trim_board = []
#             g = ScheduleGame.ScheduleGame(initial_board, trim_board,collisionRouteMap, platoon_list, 30)
#             if g.getGameEnded(initial_board,trim_board) == 0 and (g not in list(shared_games_pool)):
#                 with open(f'{root}/results/cboards/board_id_'+str(b_id)+'_init_seed.txt', 'w') as f:
#                     json.dump(info, f)
#                 shared_games_pool.append(g)
#                 print(f'platoon_n: {info[-1]}')
#                 break

def pick_game(game_pool):
        game_indx = random.randint(0, len(game_pool) - 1)
        # game = random.choice(list(self.shared_game_pool))
        game = game_pool[game_indx]
        return game_indx,game

def main():
    seed = 1
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    manager = mp.Manager()
    cpu_num = mp.cpu_count()
    write_lock = manager.Lock()
    read_lock = manager.Lock()
    shared_episode_pool = manager.list()
    shared_action_visits_pair_pool = manager.list()
    best_so_far_dict = manager.dict()
    shared_games_pool = manager.list()

    # games_pool = []
    # generate_solved_boards(games_pool)
    # generrate_conflict_boards(games_pool)
    # a=1
  

    global evaluation_games_pool
    shared_games_pool = create_boards_pool(1,80,shared_games_pool,busy = True)
    evaluation_games_pool = copy.deepcopy(shared_games_pool)
    # evaluation_games_pool = create_boards_pool(80,100,evaluation_games_pool)
    a =1


    nnet_wrap = NNetWrapper(evaluation_games_pool[-1])
    nnet_wrap.nnet = nn.DataParallel(nnet_wrap.nnet)
    nnet_wrap.nnet.share_memory()
 
    nnet_wrap.save_new_model(f'{root}/model/model0_new.h5')
    current_time = datetime.now()
    formatted_time = current_time.strftime("%Y_%m_%d_%H_%M_%S")
    logPath = f'./{formatted_time}_log.txt'

    c = Coach(CONFIG,  write_lock, read_lock, shared_games_pool,evaluation_games_pool,shared_episode_pool,shared_action_visits_pair_pool,best_so_far_dict,logPath)

    print('local machine has ', cpu_num, ' cores')
    temp = 0.75
    cput = 3.25
    last_avg_rwd = 0
    board_reward = {}
    st = time.time()

    for i in range(0, c.args.numIters):
        # bookkeeping
        # log.info(f'Starting Iter #{i} ...')
        with open(logPath, "a") as file:
            file.write(f'Starting Iter #{i} ......\n')
        # a.run()
        with open(logPath, "a") as file:
            file.write(f'temp:{temp}\n cput:{cput}\n')

        while True:
            log_loss, loss_p_log,loss_v_log,curr_nnet_wrap= c.learn(i,cput,temp,nnet_wrap)
            if log_loss and curr_nnet_wrap:
                nnet_wrap = curr_nnet_wrap
                for s, loss in log_loss.items():
                    global_summary.global_writer.add_scalar(tag='total_loss', scalar_value=loss, global_step=s)
                for s, loss in loss_p_log.items():
                    global_summary.global_writer.add_scalar(tag='policy_loss', scalar_value=loss, global_step=s)
                for s, loss in loss_v_log.items():
                    global_summary.global_writer.add_scalar(tag='value_loss', scalar_value=loss, global_step=s)
                break

        
     
           
            # if compare_models(nnet_wrap,curr_nnet_wrap):
            #     print(f'model not trained! inter{i}')
            #     break
            # else:
            #     nnet_wrap = curr_nnet_wrap

                    # evaluate policy

        if i % 5== 0:
            # cur_net_avg_rwd = self.evaluate_policy(cur_nnet_wrap,10)
            print('start evaluation..................')
            start = time.time()
            e = 3
            board_reward,avg = c.evaluate_policy(nnet_wrap,e)
            print(f'evaluate {e} episode using:{time.time()-start} sec')
            with open(logPath, "a") as file:
                file.write(f'evaluate:{avg}\n')

            if avg > last_avg_rwd:
                # self.last_avg_rwd = avg
        
                nnet_wrap.save_new_model(f'{root}/model/model{i}_new.h5')
                with open(logPath, "a") as file:
                    file.write(f'----archive a new policy------\n')

        if i % 10 == 0:
            nnet_wrap.save_new_model(f'{root}/model/model{i}_new.h5')
        temp = min(0.99,0.75+i*(1-0.75)/(c.args.numIters))
        print('i:',i)
    
            

        if board_reward != 0:
            for board_ind, rwd in board_reward.items():
                global_summary.global_writer.add_scalar(tag=f'eval_reward_board_{board_ind}', scalar_value=rwd, global_step=i)

    nnet_wrap.save_new_model(f'{root}/model/model{i}_new.h5')
    with open(logPath, "a") as file:
        file.write(f'----archive a new policy------\n')
    sp = time.time()
    d = sp - st
    print('-------------------training_time:', d)


def evaluate_policyv2(junction_id,model_id,nnet_wrap,evaluation_game_pool, cput, times,fine_tune):
    n = model_id
    win_count = 0
    win_collection = {}
    avg_reward_dict = {}
    success_trajecotry = []
    reward_collection = []
    board_transition = []

    for ind ,g in enumerate(evaluation_game_pool):
        eval_reward = []
        mcts_player = MCTSPlayer(g, nnet_wrap, c_puct=cput, n_playout=50)
        flag = 0
        r = 0
        for i in range(times):
            # print(f'board_{ind}_attempt_{i}')
            if flag ==1:
                break
            episode_reward = []
            init_board = g.getInitBoard()
            previous_board = g.get_last_sloved_boad()
            nnet_wrap.set_game(g)
            mcts_player.reset_player()
            temp_transition = []
            temp_transition.append(init_board)
            step = 0
            while True:
                
                action, pi = mcts_player.get_action_prob(ind,init_board, 0.01,step)
                _, v = nnet_wrap.predict(init_board,previous_board)
                if fine_tune:
                    fine_tune_examples[junction_id].append([init_board,previous_board,pi,v])

                # action = np.random.choice(len(pi), p=pi)
                # action = np.argmax(pi)

                # SUMO engine execute one step forward, and return a wrapped representation board
                init_board, ins_r = g.getNextState(init_board,previous_board, action, reasoning=False)
                # g.visisal_board(canonicalBoard, step=step, save=True)
                # state_transition.append(canonicalBoard)
                r = g.getGameEnded(init_board,previous_board)
                temp_transition.append(init_board)
                episode_reward.append(r)
                step += 1

                if r > 0:
                    win_count+=1
                    flag = 1
                    with open(root+r'/sim/output/PPO_res/reward_output.txt', 'a') as file:
                        # Create the formatted string
                        output_string = f'{r}\n'
                        
                        # Write the formatted string to the file
                        file.write(output_string)
                    # print(f'win:{int(ind)},reward:{r}')
                    reward_collection.append(r)
                    win_collection[ind+80] = r
                    # for step, state in enumerate(temp_transition):
                    #     g.visisal_board(n,state,previous_board,ind, step=step, save=True)
                    board_transition = copy.deepcopy(temp_transition)
                    
                    break

                if r < 0:
                    break

    #     avg_reward_dict[ind] = sum(eval_reward) / times

    # l = list(avg_reward_dict.values())

    # print(f'policy{n},win_rate:{win_count}/20')
    # print(f'policy quality:{sum(list(win_collection.values()))*(win_count/20)/20}')
    # # print(win_collection)
    

    # json_file_path = f"{root}/results/win{n}/output.json"

    # output_dict = {
    # f"policy{n}": {
    #     "win_rate": f"{win_count}/20",
    #     "win_reward_mapping": win_collection
    #     }
    # }
    # with open(json_file_path, 'w') as f:
    #     json.dump(output_dict, f, indent=4)

    # avg = sum(l)/len(l)

    return avg_reward_dict,r,board_transition

def evaluate_policy(path,evaluation_game_pool, cput, times):
    from _MCTS import MCTSPlayer
    win_count = 0
    win_collection = {}
    avg_reward_dict = {}
    success_trajecotry = []
    reward_collection = []
    nnet_wrap = NNetWrapper(evaluation_game_pool[0])
    nnet_wrap.load_full_mode(path)
    print("Load trained model")
    nnet_wrap.nnet.eval()
    board_transition = []

    for ind ,g in enumerate(evaluation_game_pool):
        eval_reward = []
        mcts_player = MCTSPlayer(g, nnet_wrap, c_puct=cput, n_playout=100)
        flag = 0
        for i in range(times):
            # print(f'board_{ind}_attempt_{i}')
            if flag ==1:
                break
            episode_reward = []
            init_board = g.getInitBoard()
            previous_board = g.get_last_sloved_boad()
            nnet_wrap.set_game(g)
            mcts_player.reset_player()
            temp_transition = []
            temp_transition.append(init_board)
            step = 0
            while True:
                
                action, pi = mcts_player.get_action_prob(ind,init_board, 0.01,step)
                # pi, v = nnet_wrap.predict(init_board,previous_board)

                # action = np.random.choice(len(pi), p=pi)
                # action = np.argmax(pi)

                # SUMO engine execute one step forward, and return a wrapped representation board
                init_board, ins_r = g.getNextState(init_board,previous_board, action, reasoning=False)
                # g.visisal_board(canonicalBoard, step=step, save=True)
                # state_transition.append(canonicalBoard)
                r = g.getGameEnded(init_board,previous_board)
                temp_transition.append(init_board)
                episode_reward.append(r)
                step += 1

                if r > 0:
                    win_count+=1
                    flag = 1
                    print(f'win:{int(ind)},reward:{r}')
                    reward_collection.append(r)
                    win_collection[ind+80] = r
                    # for step, state in enumerate(temp_transition):
                    #     g.visisal_board(n,state,previous_board,ind, step=step, save=True)
                    board_transition = copy.deepcopy(temp_transition)
                    
                    break

                if r < 0:
                    break

        avg_reward_dict[ind] = sum(eval_reward) / times

    l = list(avg_reward_dict.values())

    print(f'policy{n},win_rate:{win_count}/20')
    print(f'policy quality:{sum(list(win_collection.values()))*(win_count/20)/20}')
    # print(win_collection)
    

    json_file_path = f"{root}/results/win{n}/output.json"

    output_dict = {
    f"policy{n}": {
        "win_rate": f"{win_count}/20",
        "win_reward_mapping": win_collection
        }
    }
    with open(json_file_path, 'w') as f:
        json.dump(output_dict, f, indent=4)

    avg = sum(l)/len(l)

    return avg_reward_dict,avg,board_transition

if __name__ == "__main__":

    import global_summary
    LOAD_MODE = 0
    # training mode
    if LOAD_MODE == 0:
        # mp.set_start_method('spawn')
        main()

    # inference mode
    if LOAD_MODE == 1:
        import random
        seed = 1
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        win_count = 0
        lose_count = 0
        step = 0
        flag = 0
        cput=3.25
        evaluation_games_pool = create_boards_pool(80,100,evaluation_games_pool,busy = True)
        
        for n in range(0,230,10):
            print(f'evaluate policy:{n}')
            win_count = 0
            lose_count = 0
            path = f'{root}/model/model{n}_new.h5'
            start = time.time()
            evaluate_policy(path,evaluation_games_pool, cput, 10)
            print(f'evaluation time:',{time.time()-start})
                

