# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# from scenarios import generate_board, generate_board_v2
# from src.config import NUM_ACTS, MAX_SPEED, MAX_DISTANCE, STEP, ACTION_POOL, FLAT_ACTION, INVALID
# from scenarios import collisionRouteMap
# from ScheduleGame import MAX_CROSS_TIME
# import copy
# # from rts.src.config import grid_size
# import json
# from ScheduleGame import ScheduleGame
# import numpy as np
# device = torch.device("cpu")

# # class NNMCTSNet(nn.Module):

# #     def __init__(self, game, action_dim):
# #         super(NNMCTSNet, self).__init__()
        
# #         self.game = game
# #         self.action_dim = action_dim
# #         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
# #         # Assuming the input dimension is [4,8,3] as per your game
# #         self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1) # Input channels = 3
# #         self.bn1 = nn.BatchNorm2d(16)
# #         self.fc1 = nn.Linear(16*4*8, 32)
# #         self.fc2 = nn.Linear(32, self.action_dim)
# #         self.fc3 = nn.Linear(32, 1)

# #     def forward(self, s, mask):
# #         # Reshape the input to have a channel dimension
# #         s = s.permute(2, 0, 1).unsqueeze(0).to(self.device) # Shape [N, 3, 4, 8]
# #         x = self.conv1(s)
# #         x = self.bn1(x)
# #         x = F.leaky_relu(x)
# #         x = x.view(x.size(0), -1)  # Flatten the tensor
# #         x = F.leaky_relu(self.fc1(x))
        
# #         pi_logits = self.fc2(x)
# #         v = self.fc3(x)

# #         # Apply action mask to the logits
# #         pi_logits_masked = pi_logits + (torch.tensor(mask, device=self.device))  # Large negative value to masked actions

# #         pi = F.softmax(pi_logits_masked, dim=1)

# #         return pi, torch.tanh(v)
    


# class ResidualBlock(nn.Module):
#     def __init__(self, num_filters):
#         super(ResidualBlock, self).__init__()
#         self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=(3, 3), padding=1)
#         self.bn1 = nn.BatchNorm2d(num_filters)
#         # self.gn1 = nn.GroupNorm(5, num_filters)
#         self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=(3, 3), padding=1)
#         self.bn2 = nn.BatchNorm2d(num_filters)
#         # self.gn2 = nn.GroupNorm(5, num_filters)
#         self.relu = nn.ReLU()
#         self.dropout = nn.Dropout(0.2)

#     def forward(self, x):
        
#         out = self.conv1(x)
#         out = self.bn1(out)
#         # out = self.gn1(out)
#         out = self.relu(out)
#         out = self.conv2(out)
#         out = self.bn2(out)
#         # out = self.gn2(out)
#         out += x  # add residual (original x with matched channels) to out
#         out = self.relu(out)
#         out = self.dropout(out)
#         return out
    
# class NNMCTSNet(nn.Module):
#     def __init__(self, board_size, action_size):
#         super(NNMCTSNet, self).__init__()
#         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         self.board_size = board_size
#         self.action_size = action_size
#         self.hidden_dim = 128
#         self.num_filters = 32
#         self.tanh = nn.Tanh()
#         self.relu = nn.ReLU()
#         self.dropout = nn.Dropout(0.2)

#         self.conv = nn.Conv2d(board_size[2], self.num_filters, kernel_size=(3, 3), padding=1)

#         self.res_blocks = nn.Sequential(*[ResidualBlock(self.num_filters) for _ in range(1)])

#         self.policy_head_fc1 = nn.Linear(board_size[0] * board_size[1] * self.num_filters , self.hidden_dim)
#         self.policy_head_logits = nn.Linear(self.hidden_dim, self.action_size)   
#         self.pi = nn.Softmax(dim=-1)

#         self.value_head_fc1 = nn.Linear(board_size[0] * board_size[1] * self.num_filters, self.hidden_dim)
#         self.v = nn.Linear(self.hidden_dim, 1)

#     def forward(self, x_in_board, mask):
#         x_in_board = x_in_board.permute(2, 0, 1).unsqueeze(0).to(self.device) # Shape [N, 3, 4, 8]
#         out = self.conv(x_in_board)

#         out = self.res_blocks(out)
#         out = out.view(out.size(0), -1) 

#         policy_head = self.policy_head_fc1(out)
#         policy_head = self.relu(policy_head)
#         policy_head = self.dropout(policy_head)

#         logits = self.relu(self.policy_head_logits(policy_head))
#         logits = logits + (torch.tensor(mask, device=self.device)) 
#         pi = self.pi(logits)

#         value_head = self.value_head_fc1(out)
#         value_head = self.relu(value_head)
#         value_head = self.dropout(value_head)

#         v = torch.tanh(self.v(value_head))

#         return pi, v
    

# class Node:
#     def __init__(self, state):
#         self.state = state
#         self.children = []
#         self.parent = None
#         self.visits = 0
#         self.value = 0
#         self.policy = None
#         self.children_probs = None
#         self.action = None
#         self.expanded = False  # Added this line

# def MCTS(root, game, net, num_simulations=100, cpuct=5.0,temperature=0,alpha = 0.2):
#     for _ in range(num_simulations):
#         node = root
#         search_path = [node]
#         previous_board = game.get_last_sloved_boad()
#         game_end = game.getGameEnded(node.state,previous_board)
#         if game_end:
#             v = game_end
#         else:
#             # Selection
#             while node.children:
#                 action, node = select_child(node, cpuct)
#                 search_path.append(node)

#             # Expansion
#             if (not node.expanded) and (node.state !=None):
#                 valid_actions = game.getValidMoves_(node.state, game.get_last_sloved_boad())
                
#                 policy, value = net(torch.tensor(node.state, dtype=torch.float32).to(device), valid_actions)
#                 v = value.item()
#                 node.children_probs = policy.detach().numpy()[0]
#                 expand(node, game, valid_actions)
#                 node.expanded = True  # Mark the node as expanded

#         # Backpropagation
#         backpropagate(search_path, v, game)

#     return getActionProb(root, temperature = temperature,alpha = alpha,epsilon=0.75)


# def select_child(node, cpuct):
#     total_visits = sum(child.visits for child in node.children)
#     best_score, best_action, best_child = -np.inf, None, None
#     for child in node.children:
#         score = UCB_score(node, child, cpuct, total_visits)
#         if score > best_score:
#             best_score, best_action, best_child = score, child.action, child
#     return best_action, best_child

# def UCB_score(parent, child, cpuct, total_visits):
#     epsilon = 1e-8  # a small constant value
#     exploration = np.sqrt(parent.visits) / (1 + child.visits + epsilon)
#     return child.value / (child.visits + epsilon) + cpuct * child.policy * exploration


# def expand(node, game, valid_actions):
#     for action,vali in enumerate(valid_actions):
#         if vali == 0:
#             child_state = game.getNextState(node.state, game.get_last_sloved_boad(), action, reasoning=True)[0]
#             child = Node(child_state)
#             child.action = action
#             child.parent = node
#             child.policy = node.children_probs[action]
#             node.children.append(child)
#         else:
#             child = Node(None)
#             child.action = None
#             child.parent = node
#             child.policy = 0
#             node.children.append(child)

# def backpropagate(search_path, value, game):
#     for node in search_path:
#         node.visits += 1
#         node.value += value
#     a =1


# def getActionProb(node, temperature,alpha,epsilon):
#     visit_counts = np.array([child.visits for child in node.children])
#     visit_counts = visit_counts ** (1/temperature)
#     action_probs = visit_counts / visit_counts.sum()
#     return action_probs

# def single_player_self_play(game, net, num_games=3):
#     data = []
#     for _ in range(num_games):
#         board = game.getInitBoard()
#         previous_board = game.get_last_sloved_boad()
#         trajectory = []
#         episode_step =0

#         while True:
#             root = Node(board)  # Create a new root node for the current board state

#             # Run MCTS and get the normalized policy vector for the current board state
#             action_probs = MCTS(root, game, net, num_simulations=20,cpuct=2.0,temperature=0.8)

#             # Store board and policy for later
#             trajectory.append((board, action_probs))

#             # Select an action based on the probabilities from MCTS
#             action = np.random.choice(len(action_probs), p=action_probs)
#             next_board, _ = game.getNextState(board, previous_board, action, reasoning=True)
#             episode_step +=1
#             reward = game.getGameEnded(next_board,previous_board)

#             if reward != 0:  # game ended
#                 print(f'total_step:{episode_step}')
#                 if reward>0:
#                     print(f'reward:{reward}')
#                 # Assign rewards to the trajectory (backpropagate the reward)
#                 for board, probs in trajectory:
#                     data.append((board, probs, reward))
#                 break
#             board = next_board
#     return data

# def evaluate(game, net, num_games=3):
#     """
#     Evaluate the performance of the trained network against a baseline.
    
#     Args:
#     - game: The game environment.
#     - net: The trained neural network.
#     - baseline: A function representing the baseline policy. It takes a board state and returns an action.
#     - num_games: The number of games to play for evaluation.
    
#     Returns:
#     - Win rate of the trained network.
#     """
#     wins = 0

#     for _ in range(num_games):
#         board = game.getInitBoard()
#         previous_board = game.get_last_sloved_boad()

#         while True:
#             # If it's the trained network's turn
#             root = Node(board)
#             action_probs = MCTS(root, game, net, num_simulations=50, cpuct=5.0, temperature=0.2)
#             action = np.random.choice(len(action_probs), p=action_probs)
#             action = np.argmax(action_probs)
            
#             next_board, reward = game.getNextState(board, previous_board, action, reasoning=True)
            
#             if reward != 0:
#                 if reward == 1:  # if trained network wins
#                     wins += 1
#                 break
#             board = next_board
#             # # If it's the baseline's turn
#             # action = baseline(next_board)
#             # board, reward = game.getNextState(board, previous_board, action, reasoning=True)
            
#             # if reward != 0:
#             #     break  # baseline wins, so just move to the next game

#     return wins / num_games




# def train_network(game, net, data, lr=5e-4, epochs=10):
#     optimizer = optim.Adam(net.parameters(), lr=lr,eps=1e-5,weight_decay=1e-5)
#     # optimizer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=1e-4)
#     # optimizer = torch.optim.RMSprop(net.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
#     # optimizer = torch.optim.Adagrad(net.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
#     # optimizer = torch.optim.Adadelta(net.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)

#     criterion_value = nn.MSELoss()
#     criterion_policy = nn.CrossEntropyLoss()

#     for epoch in range(epochs):
#         total_value_loss = 0
#         total_policy_loss = 0
#         batch_count = 0
#         lambda_entropy = 0.1
#         for board, policy_target, value_target in data:
#             batch_count+=1
#             s = sum(policy_target)
#             optimizer.zero_grad()
#             valid_actions_mask = game.getValidMoves_(board, game.get_last_sloved_boad())
#             policy_pred, value_pred = net(torch.tensor(board).float(), valid_actions_mask)

#             value_loss = criterion_value(value_pred.squeeze(1), torch.tensor([value_target]).float())
#             policy_loss = criterion_policy(policy_pred, torch.tensor([np.argmax(policy_target)]))
#             entropy = -torch.sum(policy_pred * torch.log(policy_pred + 1e-9), dim=1)
            
#             total_value_loss += value_loss.item()
#             total_policy_loss += policy_loss.item()

#             loss = value_loss + policy_loss+ lambda_entropy *entropy
#             loss = loss.float()
#             loss.backward()
#                         # Perform the optimizer step and gradient clipping only every accumulation_steps
#             if batch_count%5 == 0 or batch_count == len(data) - 1:  # the second condition ensures the last batch is handled correctly
#                 torch.nn.utils.clip_grad_value_(net.parameters(), clip_value=0.2)
#                 optimizer.step()
#             # optimizer.step()

#         avg_value_loss = total_value_loss / len(data)
#         avg_policy_loss = total_policy_loss / len(data)
#         print(f"Epoch {epoch + 1}, Value Loss: {avg_value_loss}, Policy Loss: {avg_policy_loss}")

# def main_training(game_pool, num_iterations=100):
#     for game in game_pool:
#         net = NNMCTSNet(game.getBoardSize(), game.getActionSize())
#         for iteration in range(num_iterations):
#             print(f"Iteration {iteration + 1}")
#             data = single_player_self_play(game, net)
#             train_network(game, net, data)
#             if iteration % 10 == 0 :
#                 win_rate = evaluate(game, net)
#                 print(f"Win rate of the trained model against the baseline: {win_rate * 100:.2f}%")
#             # Optionally save the model
#             # torch.save(net.state_dict(), f"nnmcts_model_{iteration}.pt")

# def count_anchors(board):
#     l = []
#     for r in board:
#         for c in r:
#             if c[0] != INVALID:
#                 l.append(c[1])
#                 l.append(c[2])
#     _l = list(set(l))
#     _l.sort()
#     return _l

# def cut_board(initial_board1,initial_board2, cut_time):
#     if cut_time == -1:
#         start_time = count_anchors(initial_board1)[0]
#         lst = count_anchors(initial_board2)
   
#         min_val = lst[0]
#         max_val = lst[-1]

#         # generate list of possible float numbers with step size of 0.5
#         possible_values = np.arange(min_val,max_val+0.5,0.2)

#         # sample a float from the range
#         cut_time = round(np.random.choice(possible_values),2)


#     trim_board = copy.deepcopy(initial_board2)
#     for sublist_2d in trim_board:
#         for i, sublist in enumerate(sublist_2d):
#             if sublist != [-1, -1, -1]:
#                 if max(sublist) <= cut_time:
#                     sublist_2d[i] = [-1, -1, -1]
#                 else:
#                     sublist_2d[i] = [sublist[0]] + [min(max(val, cut_time), cut_time) if val < cut_time else val for val in sublist[1:]]
   
    
#     offset = start_time-cut_time
#     aglined_trim_board = agline_board(trim_board,offset)
#     return aglined_trim_board
    

# def agline_board(initial_board, value):
#         lst = copy.deepcopy(initial_board)
#         for sublist_2d in lst:
#             for i, sublist in enumerate(sublist_2d):
#                 if sublist[0] != -1:
#                     sublist_2d[i] = [sublist[0]] + [round(val + value,2) for val in sublist[1:]]
#         return lst

# def create_boards_pool(start_id,end_id,shared_games_pool):
#     for b_id in range(start_id,end_id): 
#         with open(f'./results/board_id_{b_id}_init_seed.txt', 'r') as s:
#             seeds = json.load(s)
#             initial_board, platoon_list,_ = generate_board(b_id, r=seeds[0], r_c=seeds[1], r_p=seeds[2], sd=seeds[3], pii=seeds[4], rebuild=True)

#             temp_id = np.random.randint(1, 100)

#             with open(f'./results/sloved_board_id_{temp_id}_init_seed.txt', 'r') as s:
#                 seeds = json.load(s)
#                 initial_board2, _,_ = generate_board(temp_id, r=seeds[0], r_c=seeds[1], r_p=seeds[2], sd=seeds[3], pii=seeds[4], rebuild=True)
#                 trim_board = cut_board(initial_board,initial_board2,cut_time=-1)
             
#                 g = ScheduleGame(initial_board,trim_board, collisionRouteMap, platoon_list, MAX_CROSS_TIME)
#                 if g.getGameEnded(initial_board,trim_board) == 0:
#                     shared_games_pool.append(g)
#     return shared_games_pool

# if __name__ == "__main__":

#     shared_games_pool = []
#     create_boards_pool(90,100,shared_games_pool)
#     main_training(shared_games_pool)