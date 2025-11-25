import copy
import gc
import logging
import time
from random import shuffle
import random
import numpy as np
from _MCTS import MCTSPlayer
from src.config_class import CONFIG
from NeuralNetworks.NNet import NNetWrapper
import torch.multiprocessing as mp
import json
import psutil
import math
from ScheduleGame_ import MAX_STEP
import torch
# torch.set_num_threads(1)
INF = -999
log = logging.getLogger(__name__)


class Coach():
    """
    This class executes the self-play + learning. It uses the functions defined
    in Game and NeuralNet. args are specified in main.py.
    """
    episodeStep = 0
    last_avg_rwd = 0

    def __init__(self, args,  write_lock, read_lock, shared_game_pool,evaluation_game_pool, shared_episode_pool,
                 shared_action_visits_pair_pool,best_so_far_dict,logPath):   
        self.args = args
        self.write_lock = write_lock
        self.read_lock = read_lock
        self.shared_game_pool = shared_game_pool
        self.evaluation_game_pool = evaluation_game_pool
        self.shared_episode_pool = shared_episode_pool
        self.shared_action_visits_pair_pool = shared_action_visits_pair_pool
        self.best_so_far = best_so_far_dict
        # self.nnet_wrap = nnet_wrap
        self.trainExamplesHistory = []  # history of examples from args.numItersForTrainExamplesHistory latest iterations
        self.logPath = logPath
        self.replay_buffer_size = 128

    def pick_game(self):
        game_indx = random.randint(0, len(list(self.shared_game_pool)) - 1)
        # game = random.choice(list(self.shared_game_pool))
        game = list(self.shared_game_pool)[game_indx]
        return game_indx,game

    def executeGame(self, i, c, temp,nnet_wrap_):
        """
        This function executes one episode of self-play, starting with player 1.
        As the game is played, each turn is added as a training example to
        trainExamples. The game is played till the game ends. After the game
        ends, the outcome of the game is used to assign values to each example
        in trainExamples.

        It uses a temp=1 if episodeStep < tempThreshold, and thereafter
        uses temp=0.

        Returns:
            trainExamples: a list of examples of the form (canonicalBoard, currPlayer, pi,v)
                           pi is the MCTS informed policy vector, v is +1 if
                           the player eventually won the game, else -1.
        """
        if len(list(self.shared_episode_pool)) > self.args.numItersForTrainExamplesHistory:
            return
        torch.set_num_threads(1)
        
        with self.read_lock:
          
            episode_action_prob = []
            exps = []
            game_indx, game = self.pick_game()
            nnet_wrap = copy.deepcopy(nnet_wrap_)
            nnet_wrap.set_game(game)
            mcts_player = MCTSPlayer(game, nnet_wrap, c_puct=c, n_playout=CONFIG.n_play_out)
            with open(self.logPath, "a") as file:
                file.write(f'start_board_{game_indx}\n')
            # print(f'start_board_{game_indx}')

        for ep in range(self.args.numEps):
            if len(list(self.shared_episode_pool)) > self.args.numItersForTrainExamplesHistory:
                break
            trainExamples = []
            init_board = game.getInitBoard()
            previous_board = game.get_last_sloved_boad()
            mcts_player.reset_player()
            
            if game.getGameEnded(init_board,previous_board) != 0:
                error = 'invalid board is fed!'
                raise error
            rest_step = MAX_STEP
            start = time.time()
            while rest_step:
                start1 = time.time()
                action, pi = mcts_player.get_action_prob(game_indx,init_board, temp,game.actual_step)
                # print(f'mcts search time_{time.time()-start1}')
                # episode_action_prob.append(lrgst_action_visits_pair)
                # stop = time.time()
                # s = np.sum(pi)
                # for b, p in sym:
                trainExamples.append([init_board,previous_board, pi, None])
                # SUMO engine execute one step forward, and return a wrapped representation board
                init_board, ins_r = game.getNextState(init_board,previous_board, action, reasoning=False)
                rest_step = MAX_STEP-game.actual_step
             
                # trainExamples[len(trainExamples) - 1][2] = ins_r
                r = game.getGameEnded(init_board,previous_board)
                
                if r != 0:     
                    with self.write_lock: 
                        if r>0:
                            if self.best_so_far.get(game_indx, INF) != INF:
                                if r > self.best_so_far[game_indx][0][3]:
                                    self.best_so_far[game_indx]= [(x[0], x[1],x[2], r) for x in trainExamples]
                            else:
                                self.best_so_far[game_indx]= [(x[0], x[1],x[2], r) for x in trainExamples]

                            exps.extend([(x[0], x[1],x[2], r) for x in trainExamples])
                        
                        if r<0:
                            value = random.uniform(0,1)
                            if self.best_so_far.get(game_indx, INF) != INF and value < 0.40:
                                exps.extend(self.best_so_far[game_indx])
                            else:
                                exps.extend([(x[0], x[1],x[2], r) for x in trainExamples])

                        # trainExamples[len(trainExamples) - 1][2] = r + ins_r
                        
                        self.shared_episode_pool.append(exps)
                        # self.shared_action_visits_pair_pool.append(episode_action_prob)
                        with open(self.logPath, "a") as file:
                            file.write(f'board_{game_indx}_episode_{ep}_reward_{r},ep_step_{game.actual_step},time_{time.time()-start}\n')
                        # print(f'board_{game_indx}_episode_{ep}_reward_{r}')
                    break
                
            if rest_step ==0 and r ==0:
                with self.write_lock:
                    r = -1
                    exps.extend([(x[0], x[1],x[2], r) for x in trainExamples])
                    self.shared_episode_pool.append(exps)
                    # self.shared_episode_pool.append([(x[0], x[1], r) for x in trainExamples])
                    with open(self.logPath, "a") as file:
                        file.write(f'board_{game_indx}_episode_{ep}_reward_{r}_exceed_max_step,time_{time.time()-start}\n')
                    # print(f'board_{game_indx}_episode_{ep}_reward_{r}_exceed_max_step')
                
        return
    
    def evaluate_policy(self, new_net, times):
        
        avg_reward_dict = {}
        for ind ,g in enumerate(self.evaluation_game_pool):
            eval_reward = []
            for _ in range(times):
                episode_reward = []
                init_board = g.getInitBoard()
                previous_board = g.get_last_sloved_boad()

                step = 0
                while True:
                    step += 1

                    a_prob, v = new_net.predict(init_board,previous_board)

                    # action = np.random.choice(len(pi), p=pi)
                    action = np.argmax(a_prob)

                    # SUMO engine execute one step forward, and return a wrapped representation board
                    init_board, ins_r = g.getNextState(init_board,previous_board, action, reasoning=False)
                    # g.visisal_board(canonicalBoard, step=step, save=True)
                    # state_transition.append(canonicalBoard)
                    r = g.getGameEnded(init_board,previous_board)
                    episode_reward.append(r)

                    if r != 0:
                        eval_reward.append(sum(episode_reward))
                        break

            avg_reward_dict[ind] = sum(eval_reward) / times
        l = list(avg_reward_dict.values())
        avg = sum(l)/len(l)
        return avg_reward_dict,avg
    

    def learn(self, i,c,temp,nnet_wrap):

        """
        Performs numIters iterations with numEps episodes of self-play in each
        iteration. After every iteration, it retrains neural network with
        examples in trainExamples (which has a maximum length of maxlenofQueue).
        It then pits the new neural network against the old one and accepts it
        only if it wins >= updateThreshold fraction of games.
        """

        cur_nnet_wrap = 0
        processes = []
        log_loss = {}
        loss_p_log= {}
        loss_v_log= {}
        ep = 0
        while len(processes) < self.args.numJobs:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory_percent = psutil.virtual_memory().percent
            if cpu_percent < 80 and memory_percent<80:
                print(f'cpu:{cpu_percent}%,ram:{memory_percent}%')
                new_process = mp.Process(target=self.executeGame, args=(i,c, temp,nnet_wrap))
                new_process.start()
                processes.append(new_process)
                ep+=1
            else:
                # If the CPU usage is still above the threshold, sleep for a while and check again
                time.sleep(10)

        # Wait for all the processes to finish
        for process in processes:
            process.join()


        # if i % 10 == 0:
        #     temp = copy.deepcopy(list(self.shared_action_visits_pair_pool))

        #     # Use json.dumps() to convert the list to a JSON string
        #     json_string = json.dumps(temp)

        #     # Write the JSON string to a file
        #     with open(f'./results/iter_{i}_action_visits.json', 'w') as f:
        #         f.write(json_string)

        self.shared_action_visits_pair_pool[:] = []

        # save the iteration examples to the history
       
        # self.trainExamplesHistory.extend(temp)
        # self.shared_episode_pool[:] = []

        # if len(list(self.shared_episode_pool)) >= self.args.numItersForTrainExamplesHistory:
        if len(list(self.trainExamplesHistory )) >= self.args.numItersForTrainExamplesHistory:
            log.warning(
                f"Removing the oldest entry in trainExamples. len(trainExamplesHistory) = {len(self.trainExamplesHistory)}")
            
            self.trainExamplesHistory = self.trainExamplesHistory[100:]

        if len(list(self.shared_episode_pool)) >= self.replay_buffer_size:
            sampled_trainExamplesHistory = []
            trainExamples = []
            # self.trainExamplesHistory = copy.deepcopy(list(self.shared_episode_pool))
            self.trainExamplesHistory.extend(list(self.shared_episode_pool))
            self.shared_episode_pool[:] = []
            
            # sampled_trainExamplesHistory = random.sample(self.trainExamplesHistory,self.replay_buffer_size)

            # weighted sample method, put more weights to the later entries in the history
            # Calculate weights for sampling, where recent entries are weighted higher
            history_length = len(self.trainExamplesHistory)
            weights = [i / history_length for i in range(1, history_length + 1)]  # Linear weighting
            # You could also use exponential weights for stronger prioritization of recent entries.

            # Sample with weights, using min to ensure you don't sample more than history length
            sampled_trainExamplesHistory = random.choices(
                self.trainExamplesHistory, weights=weights, k=min(self.replay_buffer_size, history_length)
            )

            for ep in sampled_trainExamplesHistory:
                trainExamples.extend(ep)

            

            # for ep in self.trainExamplesHistory:
            #     trainExamples.extend(ep)

            shuffle(trainExamples)
#             torch.set_num_threads(1)
            
            cur_nnet_wrap = copy.deepcopy(nnet_wrap)
            # log_loss = cur_nnet_wrap.train(trainExamples, i)
            start = time.time()
            log_loss,loss_p_log,loss_v_log = cur_nnet_wrap.train(self.args,trainExamples, i)
       
            print(f'train {self.args.epochs} epoch using:{time.time()-start} sec')
            with open(self.logPath, "a") as file:
                file.write(f'train_iter_{i}_done\n')
            # print(f'train_iter_{i}_done')                
            # self.trainExamplesHistory[:] = []
            # self.trainExamplesHistory = self.trainExamplesHistory[50:]
        return log_loss,loss_p_log,loss_v_log,cur_nnet_wrap

