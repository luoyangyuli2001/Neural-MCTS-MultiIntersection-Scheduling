import os
import sys
import numpy as np
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from datetime import datetime

sys.path.append('../..')
from NeuralNetworks.NeuralNet import NeuralNet
from NeuralNetworks.RTSNNet import RTSNNet1,RTSNNet2,RTSNNet3,RTSNNet4,VNet,PNet
from src.config_class import CONFIG
from normalization import Normalization

from ScheduleGame_ import MAX_CROSS_TIME

"""
NNet.py

NNet wrapper uses defined nnet model to train and predict

funny error message from tf :) - tensorflow.python.framework.errors_impl.NotFoundError: No algorithm worked!
"""
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

policy_loss_fn = nn.CrossEntropyLoss()
value_loss_fn = nn.MSELoss()




def board_normalize(init_board):
    return np.array(init_board) / MAX_CROSS_TIME


# noinspection PyMissingConstructor
class NNetWrapper(NeuralNet):
    optimizer = 0
    scheduler = 0
    best_loss = 1e4
    lr = CONFIG.lr
    count = 0
    min_lr = 1e-10
    fine_tune_lr = 1e-4

    def __init__(self, game):
        """
        Creates nnet wrapper with game configuration and encoder
        :param game: game configuration
        :param encoder: encoded that will be used for training and later predictions
        """
        # default
        self.game = game
        board_size = self.game.getBoardSize()
        action_size = self.game.getActionSize()

        self.nnet = RTSNNet4(board_size, action_size)

        # self.vnet = VNet(board_size, action_size)
        # self.pnet = PNet(board_size, action_size)
        # self.v_optimizer = optim.Adam(self.vnet.parameters(), lr=self.lr/2,eps=1e-5,weight_decay=1e-4)
        # self.p_optimizer = optim.Adam(self.pnet.parameters(), lr=self.lr,eps=1e-5,weight_decay=1e-4)

     
        self.optimizer = optim.Adam(self.nnet.parameters(), lr=self.lr,eps=1e-5,weight_decay=1e-4)
        # self.optimizer = torch.optim.SGD(self.nnet.parameters(), lr=self.lr)
        # self.optimizer = torch.optim.RMSprop(self.nnet.parameters(), lr=self.lr, eps=1e-5)
        # self.optimizer= torch.optim.Adagrad(self.nnet.parameters(), lr=self.lr, eps=1e-5)
        # self.optimizer = torch.optim.Adadelta(self.nnet.parameters(), lr=self.lr, eps=1e-5)

        self.scheduler = lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.1, patience=10, verbose=True)
        
    def set_game(self,game):
        self.game = game

    def compute_l2_reg(self):
        l2_reg = 0.0
        for param in self.nnet.parameters():
            l2_reg += torch.sum(param ** 2)
        return l2_reg

    # Define custom loss functions
    def value_loss(self,y_true, y_pred):
        value_loss = nn.MSELoss()(y_true.view(-1), y_pred.view(-1))
        # return torch.mean(torch.pow(y_true - y_pred, 2))
        return value_loss


    def policy_loss(self,y_true, y_pred):
        policy_loss = nn.CrossEntropyLoss()(y_pred, y_true)
        # l2_reg = 1e-4 * sum(param.pow(2.0).sum() for param in self.nnet.parameters())
        entropy = -torch.mean(torch.sum(y_pred * torch.log(y_pred + 1e-9), dim=1)) 
        entropy_loss = -entropy
        policy_loss_= policy_loss + 0.5*entropy_loss
        return policy_loss_
        # eps = 1e-10
        # y_pred = torch.clamp(y_pred, eps, 1.0 - eps)
        # loss = -torch.mean(torch.sum(y_true * torch.log(y_pred), dim=-1))
        # loss += 1e-3 * self.compute_l2_reg()
        # return loss


    def total_loss(self,y_true, y_pred):    
        policy_loss = self.policy_loss(y_true[0], y_pred[0])
        v_loss = self.value_loss(y_true[1], y_pred[1].squeeze())   
        t_loss = policy_loss + v_loss
        
        return t_loss,policy_loss,v_loss
    
    def lr_decay(self, i):
        # if i>0 and i % 50 == 0:
        #     # decay = (CONFIG.numIters - i) / CONFIG.numIters
        #     for param_group in self.p_optimizer.param_groups:
        #         param_group['lr'] = max(self.min_lr, param_group['lr'] * 0.5)
        # p_lr = self.p_optimizer.param_groups[0]['lr']

        # if i>0 and i % 100 == 0:
        #     # decay = (CONFIG.numIters - i) / CONFIG.numIters
        #     for param_group in self.v_optimizer.param_groups:
        #         param_group['lr'] = max(self.min_lr, param_group['lr'] * 0.5)
        # v_lr = self.v_optimizer.param_groups[0]['lr']
        # print(f'p_lr:{p_lr},v_lr:{v_lr}')

        if i>0 and i % 10 == 0:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = max(self.min_lr, param_group['lr'] * 0.5)
        lr = self.optimizer.param_groups[0]['lr']
        print(f'learning_rate:{lr}')

    def train(self,args, examples, i):
        """
        Encodes examples using one of 2 encoders and starts fitting.
        :param examples: list of examples, each example is of form (board,prev_board, pi, v)
        """
        b = []
        pb = []
        m = []
        p = []
        v = []
        self.count = 0
        loss_log = {}
        loss_p_log = {}
        loss_v_log = {}
        data_len = len(examples)

        for example in examples:
            board = example[0]
            previous_board = example[1]

            action_mask = self.game.getValidMoves_(board,previous_board)

            # normalize board
            board = board_normalize(board)
            pboard = board_normalize(previous_board)
            
            b.append(board)
            pb.append(pboard)
            m.append(action_mask)

            p.append(example[2])
            v.append(example[3])

        b = np.asarray(b, dtype=float)
        pb = np.asarray(pb, dtype=float)
        m = np.asarray(m, dtype=float)
        p = np.asarray(p, dtype=float)
        v = np.asarray(v, dtype=float)
      
        num_batches = math.ceil(data_len / int(args.batch_size))

        # b_tensor = torch.tensor(b, dtype=torch.float32).to(device)
        # b_tensor = b_tensor.permute(0, 3, 1, 2)
        # m_tensor = torch.tensor(m, dtype=torch.float32).to(device)
        # p_tensor = torch.tensor(p, dtype=torch.float32).to(device)
        # v_tensor = torch.tensor(v, dtype=torch.float32).to(device)

        # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=CONFIG.epochs - 5, gamma=0.2)
        # self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, factor=0.9, patience=3,verbose=True)
        for batch_indx in range(num_batches):
        # for epoch in range(CONFIG.epochs):
            batch_t_loss = []
            batch_p_loss = []
            batch_v_loss = []
            # for batch_indx in range(num_batches):
            for epoch in range(CONFIG.epochs):

                start_indx = batch_indx*int(args.batch_size)
                end_indx = min((batch_indx + 1) * int(args.batch_size), data_len)

                b_tensor = torch.tensor(b[start_indx:end_indx], dtype=torch.float32).to(device)
                pb_tensor = torch.tensor(pb[start_indx:end_indx], dtype=torch.float32).to(device)
                # b_tensor = b_tensor.permute(0, 3, 1, 2)
                m_tensor = torch.tensor(m[start_indx:end_indx], dtype=torch.float32).to(device)
                p_tensor = torch.tensor(p[start_indx:end_indx], dtype=torch.float32).to(device)
                v_tensor = torch.tensor(v[start_indx:end_indx], dtype=torch.float32).to(device)

                # ----------------------------------------------------------------------------------
                # pi_pred = self.pnet(b_tensor, m_tensor)
                # v_pred = self.vnet(b_tensor, m_tensor)

                # # Calculate losses separately
                # policy_loss = self.policy_loss(p_tensor, pi_pred)
                # value_loss = self.value_loss(v_tensor, v_pred)
                
                # # Backpropagate policy loss
                # self.p_optimizer.zero_grad()
                # policy_loss.backward()
                # # Gradient clipping for PNet
                # torch.nn.utils.clip_grad_value_(self.pnet.parameters(), clip_value=0.2)
                # # Optimizer step for PNet
                # self.p_optimizer.step()

                # # Backpropagate value loss
                # self.v_optimizer.zero_grad()
                # value_loss.backward()
                # # Gradient clipping for VNet
                # torch.nn.utils.clip_grad_value_(self.vnet.parameters(), clip_value=0.2)
                # # Optimizer step for VNet
                # self.v_optimizer.step()
                # ----------------------------------------------------------------------------------


                # Training
                self.optimizer.zero_grad()
                pi_pred, v_pred = self.nnet(b_tensor,pb_tensor, m_tensor)
                t_loss,policy_loss,value_loss = self.total_loss([p_tensor, v_tensor], [pi_pred, v_pred])
                # self.scheduler.step(loss)
                t_loss.backward()


                batch_t_loss.append(float(policy_loss.item()+value_loss.item()))
                batch_p_loss.append(float(policy_loss.item()))
                batch_v_loss.append(float(value_loss.item()))

                # # Perform the optimizer step and gradient clipping only every accumulation_steps
                # if (batch_indx + 1) % accumulation_steps == 0 or batch_indx == num_batches - 1:  # the second condition ensures the last batch is handled correctly
                #     torch.nn.utils.clip_grad_value_(self.nnet.parameters(), clip_value=0.2)
                #     self.optimizer.step()
      

                # torch.nn.utils.clip_grad_value_(self.nnet.parameters(), clip_value=1.0)
                # self.optimizer.step()
                
                
                # Update learning rate
                # self.scheduler.step(loss)
                # Print loss
            s = i * CONFIG.epochs + epoch
            # if epoch % CONFIG.validation_freq == 0:
            loss_log[s] = float(sum(batch_t_loss)/len(batch_t_loss))
            loss_p_log[s] = float(sum(batch_p_loss)/len(batch_p_loss))
            loss_v_log[s] = float(sum(batch_v_loss)/len(batch_v_loss))

            # if float(loss.item()) < self.best_loss:
            #     self.best_loss = float(loss.item())
            # else:
            #     self.count += 1
            #     if self.count > 10:
            #         self.count = 0
            #         for param_group in self.optimizer.param_groups:
            #             lr = param_group['lr']
            #             param_group['lr'] *= 0.95
            #             param_group['lr'] = max(self.min_lr, param_group['lr'])
            #         self.lr = float(self.optimizer.param_groups[0]['lr'])
            #         print(f'--------learning_rate:{self.lr}---------')
            # # print("Epoch: {} Loss: {:.4f}".format(epoch, loss.item()))

        self.lr_decay(i)
        return loss_log,loss_p_log,loss_v_log
    

    def fine_tune(self, args, examples, i, freeze_until_layer=None):
        """
        Fine-tunes the neural network using a batch of examples.
        
        :param args: Arguments for training configuration, including batch size and learning rate.
        :param examples: List of examples, each example is of form (board, prev_board, pi, v).
        :param i: Index or identifier for the training session.
        :param freeze_until_layer: Specify the layer index until which to freeze (exclusive).
        """

        # Set the learning rate for fine-tuning
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = max(self.min_lr, self.fine_tune_lr)

        # Freeze layers up to the specified layer index
        if freeze_until_layer is not None:
            for layer_idx, param in enumerate(self.nnet.parameters()):
                if layer_idx < freeze_until_layer:
                    param.requires_grad = False
                else:
                    param.requires_grad = True

        # Initialize lists for data processing
        boards = []
        prev_boards = []
        masks = []
        policies = []
        values = []
        data_len = len(examples)

        # Initialize logs for tracking losses
        loss_log = {}
        loss_p_log = {}
        loss_v_log = {}

        # Preprocess examples and normalize boards
        for example in examples:
            board = example[0]
            previous_board = example[1]
            
            # Get valid action mask and normalize boards
            action_mask = self.game.getValidMoves_(board, previous_board)
            normalized_board = board_normalize(board)
            normalized_prev_board = board_normalize(previous_board)
            
            # Append data for batching
            boards.append(normalized_board)
            prev_boards.append(normalized_prev_board)
            masks.append(action_mask)
            policies.append(example[2])
            values.append(example[3])

        # Convert lists to numpy arrays for tensor conversion
        boards = np.asarray(boards, dtype=np.float32)
        prev_boards = np.asarray(prev_boards, dtype=np.float32)
        masks = np.asarray(masks, dtype=np.float32)
        policies = np.asarray(policies, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)

        # Calculate the number of batches
        num_batches = math.ceil(data_len / int(args.batch_size))



        # Training loop over epochs and batches
        for epoch in range(CONFIG.epochs):
            batch_t_loss = []
            batch_p_loss = []
            batch_v_loss = []
            
            for batch_index in range(num_batches):
                start_index = batch_index * int(args.batch_size)
                end_index = min((batch_index + 1) * int(args.batch_size), data_len)

                # Convert batch data to tensors
                b_tensor = torch.tensor(boards[start_index:end_index]).to(device)
                pb_tensor = torch.tensor(prev_boards[start_index:end_index]).to(device)
                m_tensor = torch.tensor(masks[start_index:end_index]).to(device)
                p_tensor = torch.tensor(policies[start_index:end_index]).to(device)
                v_tensor = torch.tensor(values[start_index:end_index]).to(device)

                # Reset gradients
                self.optimizer.zero_grad()
                
                # Forward pass through the network
                pi_pred, v_pred = self.nnet(b_tensor, pb_tensor, m_tensor)
                
                # Compute total, policy, and value losses
                t_loss, policy_loss, value_loss = self.total_loss([p_tensor, v_tensor], [pi_pred, v_pred])

                # Backpropagation
                t_loss.backward()
                self.optimizer.step()

                # Record losses for the batch
                batch_t_loss.append(t_loss.item())
                batch_p_loss.append(policy_loss.item())
                batch_v_loss.append(value_loss.item())

            # Log average losses per epoch
            s = i * CONFIG.epochs + epoch
            loss_log[s] = sum(batch_t_loss) / len(batch_t_loss)
            loss_p_log[s] = sum(batch_p_loss) / len(batch_p_loss)
            loss_v_log[s] = sum(batch_v_loss) / len(batch_v_loss)

            print(f"Epoch {epoch + 1}/{CONFIG.epochs}, Total Loss: {loss_log[s]:.4f}, "
                f"Policy Loss: {loss_p_log[s]:.4f}, Value Loss: {loss_v_log[s]:.4f}")
        
        return loss_log, loss_p_log, loss_v_log


    def predict(self, board,previous_board, player=None):
        """
        Predicts action.
        It encodes board with encoder, that has been used for learning.
        :param board: specific board
        :param player: specific player
        :return: vector of predicted actions and win prediction (Pi, V)
        """
        
        action_mask_ = self.game.getValidMoves_(board,previous_board)

        # normalize board
        board = board_normalize(board)
        board = torch.tensor(board, dtype=torch.float32)
        board = board.unsqueeze(0)
        # board = board.permute(0, 3, 1, 2)

        pboard = board_normalize(previous_board)
        pboard = torch.tensor(pboard, dtype=torch.float32)
        pboard = pboard.unsqueeze(0)

        action_mask = torch.tensor(action_mask_, dtype=torch.float32)
        action_mask = action_mask.unsqueeze(0)

        with torch.no_grad():
            # run
            mask_pi, v = self.nnet(board, pboard,action_mask)

            # mask_pi = self.pnet(board, action_mask)
            # v = self.vnet(board,action_mask)

            mask_pi = np.squeeze(mask_pi.numpy())
            v = np.squeeze(v.numpy())
            return mask_pi, v

    def save_new_model(self, path):
        torch.save(self.nnet.state_dict(), path)

    def load_full_mode(self, path):
        # self.nnet.load_state_dict(torch.load(path))
        state_dict = torch.load(path)
        new_state_dict = {}
        for key in state_dict.keys():
            new_key = key.replace("module.", "")
            new_state_dict[new_key] = state_dict[key]
        self.nnet.load_state_dict(new_state_dict)
