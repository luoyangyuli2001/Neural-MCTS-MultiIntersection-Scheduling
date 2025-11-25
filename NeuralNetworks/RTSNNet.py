import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
sys.path.append('../..')
# from src.config_class import CONFIG

# from src.config import PARENT_ROOT
def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)

def initialize_weights_xavier(layer):
    nn.init.xavier_uniform_(layer.weight)
    nn.init.constant_(layer.bias, 0)

def initialize_weights_kaiming(layer):
    nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
    nn.init.constant_(layer.bias, 0)

# Adding a Transformer Layer
class TransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward):
        super(TransformerLayer, self).__init__()
        
        self.encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward)
        self.transformer_encoder = TransformerEncoder(self.encoder_layer, num_layers=1)
        
    def forward(self, x):
        x = x.permute(2, 0, 1)  # (batch, seq_len, feature) => (seq_len, batch, feature)
        x = self.transformer_encoder(x)
        x = x.permute(1, 0, 2)  # (seq_len, batch, feature) => (batch, seq_len, feature)
        return x
    
class ResidualBlock(nn.Module):
    def __init__(self, num_filters):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        # self.gn1 = nn.GroupNorm(5, num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)
        # self.gn2 = nn.GroupNorm(5, num_filters)
        self.relu = nn.ReLU()
        self.encoder_layer = TransformerEncoderLayer(num_filters, 4, num_filters)
        self.transformer_encoder = TransformerEncoder(self.encoder_layer, num_layers=1)
       
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        # out = self.gn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        # out = self.gn2(out)



        # Transformer layer
        b, c, h, w = out.shape
        out_flat = out.view(b, c, h * w).permute(0, 2, 1)  # Flatten and permute for Transformer
        out_trans = self.transformer_encoder(out_flat.permute(1, 0, 2)).permute(1, 0, 2)  # Apply transformer
        out_trans = out_trans.permute(0, 2, 1).view(b, c, h, w)  # Restore original dimensions

        # Combine and apply ReLU
        out = self.relu(out + out_trans + x)

        # out += x  # add residual (original x with matched channels) to out
        # out = self.relu(out)
        return out
         
class RTSNNet1(nn.Module):
    def __init__(self, board_size, action_size):
        super(RTSNNet1, self).__init__()
        self.board_size = board_size
        self.action_size = action_size
        self.hidden_dim = 512
        self.num_filters = 32
        # self.transformer = TransformerLayer(self.num_filters, 4, self.hidden_dim)
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

        self.conv = nn.Conv2d(board_size[2], self.num_filters, kernel_size=(3, 3), padding=1)
        self.max_pool1 = nn.MaxPool2d(2, stride=2) 

        self.res_blocks = nn.Sequential(*[ResidualBlock(self.num_filters) for _ in range(10)])
        self.max_pool2 = nn.MaxPool2d(2, stride=2) 

        new_board_size = (board_size[0]//4, board_size[1]//4) 

        self.policy_head_fc1 = nn.Linear(new_board_size[0] * new_board_size[1] * self.num_filters , self.hidden_dim)
        self.policy_head_fc2 = nn.Linear(self.hidden_dim,self.hidden_dim)
        self.policy_head_logits = nn.Linear(self.hidden_dim, self.action_size)   
        self.pi = nn.Softmax(dim=-1)

        self.value_head_fc1 = nn.Linear(new_board_size[0] * new_board_size[1] * self.num_filters, self.hidden_dim)
        self.value_head_fc2 = nn.Linear(self.hidden_dim,self.hidden_dim)
        self.v = nn.Linear(self.hidden_dim, 1)

    def forward(self, x_in_board, x_in_valid):

        out = self.conv(x_in_board)
        out = self.max_pool1(out)

        out = self.res_blocks(out)

        out = self.max_pool2(out)
        out = out.reshape(out.size(0), -1) 

        policy_head = self.policy_head_fc1(out)
        policy_head = self.relu(policy_head)
        policy_head = self.policy_head_fc2(policy_head)
        policy_head = self.relu(policy_head)
        policy_head = self.dropout(policy_head)

        logits = self.relu(self.policy_head_logits(policy_head))
        logits = logits + x_in_valid
        pi = self.pi(logits)

        value_head = self.value_head_fc1(out)
        value_head = self.relu(value_head)
        value_head = self.value_head_fc2(value_head)
        value_head = self.relu(value_head)
        value_head = self.dropout(value_head)

        v = self.v(value_head)

        return pi, v

class RTSNNet2(nn.Module):
    def __init__(self, board_size, action_size):
        super(RTSNNet2, self).__init__()
        self.board_size = board_size
        self.action_size = action_size
        self.hidden_dim = 512
        self.num_fc_layers = 6
        self.flatten = nn.Flatten()
        self.fc_layers = nn.ModuleList()

        # self.transformer = TransformerLayer(self.num_filters, 4, self.hidden_dim)
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

        # Initialize the first fully connected layer
        first_layer = nn.Linear(board_size[0] * board_size[1] * board_size[2], self.hidden_dim)
        nn.init.orthogonal_(first_layer.weight)  # Orthogonal initialization of weights
        nn.init.constant_(first_layer.bias, 0.0)  # Constant initialization of biases
        self.fc_layers.append(first_layer)

        # Initialize the rest of the fully connected layers
        for _ in range(self.num_fc_layers):
            layer = nn.Linear(self.hidden_dim, self.hidden_dim)
            nn.init.orthogonal_(layer.weight)  # Orthogonal initialization of weights
            nn.init.constant_(layer.bias, 0.0)  # Constant initialization of biases
            self.fc_layers.append(layer)

        # Output layers for policy and value
        self.policy_logits = nn.Linear(self.hidden_dim, self.action_size)
        nn.init.orthogonal_(self.policy_logits.weight)  # Orthogonal initialization of weights
        nn.init.constant_(self.policy_logits.bias, 0.0)  # Constant initialization of biases

        self.pi = nn.Softmax(dim=-1)
        self.v = nn.Linear(self.hidden_dim, 1)
        nn.init.orthogonal_(self.v.weight)  # Orthogonal initialization of weights
        nn.init.constant_(self.v.bias, 0.0)  # Constant initialization of biases

    def forward(self, x_in_board, x_in_valid):
        x = self.flatten(x_in_board)

        for layer in self.fc_layers:
            x = layer(x)
            x = self.tanh(x)
            x = self.dropout(x)

        logits = self.policy_logits(x)
        logits = logits + x_in_valid  # Apply mask for valid actions
        pi = self.pi(logits)
        v = self.v(x)

        return pi, v

class RTSNNet3(nn.Module):
    def __init__(self, board_size, action_size):
        super(RTSNNet3, self).__init__()
        self.board_size = board_size
        self.action_size = action_size
        self.hidden_dim = 512
        self.num_fc_layers = 6
        self.flatten = nn.Flatten()
        self.fc_layers = nn.ModuleList()

        # self.transformer = TransformerLayer(self.num_filters, 4, self.hidden_dim)
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

        self.fc_layers.append(nn.Linear(board_size[0]*board_size[1]*board_size[2] , self.hidden_dim))
        for _ in range(self.num_fc_layers):
            self.fc_layers.append(nn.Linear(self.hidden_dim,self.hidden_dim))


        self.policy_logits = nn.Linear(self.hidden_dim, self.action_size)   

        self.pi = nn.Softmax(dim=-1)
        self.v = nn.Linear(self.hidden_dim, 1)

    def forward(self, x_in_board, x_in_valid):
        x = self.flatten(x_in_board)

        for layer in self.fc_layers:
            x = layer(x)
            x = self.tanh(x)
            x = self.dropout(x)


        logits = self.policy_logits(x)

        logits = logits + x_in_valid

        pi = self.pi(logits)
        v = self.v(x)

        return pi, v

class RTSNNet4(nn.Module):
    def __init__(self,  board_size, action_size):
        super(RTSNNet4, self).__init__()
        self.board_size = board_size
        self.action_size = action_size
        self.hidden_dim = 512
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.flatten = nn.Flatten()
        self.fc_layers = nn.ModuleList()
        self.num_fc_layers = 3

        first_layer = nn.Linear(board_size[0]*board_size[1]*board_size[2]*2, self.hidden_dim)
        # orthogonal_init(first_layer)
        initialize_weights_xavier(first_layer)
        self.fc_layers.append(first_layer)

        for _ in range(self.num_fc_layers):
            layer = nn.Linear(self.hidden_dim, self.hidden_dim)
            # orthogonal_init(layer)
            initialize_weights_xavier(layer)
            self.fc_layers.append(layer)

        self.policy_logits = nn.Linear(self.hidden_dim, self.action_size)
        # orthogonal_init(self.policy_logits,gain = 0.01)   
        initialize_weights_xavier(self.policy_logits)  

        self.pi = nn.Softmax(dim=1)

        self.v = nn.Linear(self.hidden_dim, 1)   
        # orthogonal_init(self.v)   
        initialize_weights_xavier(self.v)


    def forward(self, x_in_board, sloved_in_board, x_in_valid):
        flt_1 = self.flatten(x_in_board)
        flt_2= self.flatten(sloved_in_board)
        x = torch.cat([flt_1, flt_2], dim=1) 
    
        for layer in self.fc_layers:
            x = layer(x)
            x = self.tanh(x)
            x = self.dropout(x)

        logits = self.policy_logits(x)
        logits = logits + x_in_valid
        pi = self.pi(logits)
        v = self.v(x)

        return pi,v

class PNet(nn.Module):
    def __init__(self, board_size, action_size):
        super(PNet, self).__init__()
        self.board_size = board_size
        self.action_size = action_size
        self.hidden_dim = 512
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.flatten = nn.Flatten()
        self.fc_layers = nn.ModuleList()
        self.num_fc_layers = 3

        self.fc_layers.append(nn.Linear(board_size[0]*board_size[1]*board_size[2] , self.hidden_dim))
        for _ in range(self.num_fc_layers):
            self.fc_layers.append(nn.Linear(self.hidden_dim,self.hidden_dim))

        self.policy_logits = nn.Linear(self.hidden_dim, self.action_size)   
        self.pi = nn.Softmax(dim=-1)


    def forward(self, x_in_board, x_in_valid):
        x = self.flatten(x_in_board)
        
        for layer in self.fc_layers:
            x = layer(x)
            x = self.tanh(x)
            x = self.dropout(x)

        logits = self.policy_logits(x)
        logits = logits + x_in_valid
        pi = self.pi(logits)

        return pi
    
class VNet(nn.Module):
    def __init__(self, board_size, action_size):
        super(VNet, self).__init__()
        self.board_size = board_size
        self.action_size = action_size
        self.hidden_dim = 512
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.flatten = nn.Flatten()
        self.fc_layers = nn.ModuleList()
        self.num_fc_layers = 3

        self.fc_layers.append(nn.Linear(board_size[0]*board_size[1]*board_size[2] , self.hidden_dim))
        for _ in range(self.num_fc_layers):
            self.fc_layers.append(nn.Linear(self.hidden_dim,self.hidden_dim))

        self.v = nn.Linear(self.hidden_dim, 1)   


    def forward(self, x_in_board, x_in_valid):
        x = self.flatten(x_in_board)

        for layer in self.fc_layers:
            x = layer(x)
            x = self.tanh(x)
            x = self.dropout(x)

        v = self.v(x)

        return  v
    
    
class Actor(nn.Module):
    def __init__(self, args):
        super(Actor, self).__init__()
        self.hidden_dim = 512
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.flatten = nn.Flatten()
        self.fc_layers = nn.ModuleList()
        self.num_fc_layers = 6

        first_layer = nn.Linear(args.state_dim[0]*args.state_dim[1]*args.state_dim[2]*2, args.hidden_width)
        # orthogonal_init(first_layer)
        initialize_weights_xavier(first_layer)
        self.fc_layers.append(first_layer)

        for _ in range(self.num_fc_layers):
            layer = nn.Linear(args.hidden_width, args.hidden_width)
            # orthogonal_init(layer)
            initialize_weights_xavier(layer)
            self.fc_layers.append(layer)

        self.policy_logits = nn.Linear(args.hidden_width, args.action_dim)
        # orthogonal_init(self.policy_logits,gain = 0.01)   
        initialize_weights_xavier(self.policy_logits)  

        self.pi = nn.Softmax(dim=1)


    def forward(self, x_in_board, sloved_in_board, x_in_valid):
        flt_1 = self.flatten(x_in_board)
        flt_2= self.flatten(sloved_in_board)
        x = torch.cat([flt_1, flt_2], dim=1) 
    
        for layer in self.fc_layers:
            x = layer(x)
            x = self.tanh(x)
            x = self.dropout(x)

        logits = self.policy_logits(x)
        logits = logits + x_in_valid
        pi = self.pi(logits)

        return pi
    
class Critic(nn.Module):
    def __init__(self, args):
        super(Critic, self).__init__()
        self.hidden_dim = 512
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.flatten = nn.Flatten()
        self.fc_layers = nn.ModuleList()
        self.num_fc_layers = 6

        first_layer = nn.Linear(args.state_dim[0]*args.state_dim[1]*args.state_dim[2]*2, args.hidden_width)
        # orthogonal_init(first_layer)
        initialize_weights_xavier(first_layer)
        self.fc_layers.append(first_layer)
        for _ in range(self.num_fc_layers):
            layer = nn.Linear(args.hidden_width, args.hidden_width)
            # orthogonal_init(layer)
            initialize_weights_xavier(layer)
            self.fc_layers.append(layer)

        self.v = nn.Linear(args.hidden_width, 1)   
        # orthogonal_init(self.v)   
        initialize_weights_xavier(self.v)

    def forward(self, x_in_board,sloved_in_board):
        flt_1 = self.flatten(x_in_board)
        flt_2= self.flatten(sloved_in_board)
        x = torch.cat([flt_1, flt_2], dim=1) 

        for layer in self.fc_layers:
            x = layer(x)
            x = self.tanh(x)
            x = self.dropout(x)

        v = self.v(x)

        return  v