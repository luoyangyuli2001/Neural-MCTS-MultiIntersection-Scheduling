import torch
import torch.nn as nn
action_map = [1,2,3,4]
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        return self.relu(x)

class PolicyHead(nn.Module):
    def __init__(self, input_dim, action_dim):
        super(PolicyHead, self).__init__()
        self.fc1 = nn.Linear(input_dim, action_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x = self.fc1(x)
        return self.softmax(x)

class AutoregressiveActor:
    def __init__(self, state_dim, action_dim):
        hidden_dim = 128
        self.policy_network = PolicyNetwork(state_dim, hidden_dim)
        self.policy_heads = [PolicyHead(hidden_dim, action_dim), PolicyHead(hidden_dim + 1, action_dim),
                             PolicyHead(hidden_dim + 1, action_dim), PolicyHead(hidden_dim + 1, action_dim)]
        self.state = torch.rand(state_dim)

    def act(self):
        actions = []
        total_value = 0
        hidden_state = self.policy_network(self.state)
        # Normalizing hidden state
        hidden_state = (hidden_state - torch.mean(hidden_state)) / torch.std(hidden_state)

        for i, head in enumerate(self.policy_heads):
            if i == 0:
                input_to_head = hidden_state
            else:
                previous_action = actions[-1] # Ensure the previous action is a 1-dim tensor

                # Normalizing previous action
                nrom_action = (previous_action - action_map[0]) /(action_map[-1]-action_map[0])

                input_to_head = torch.cat([hidden_state, torch.tensor(nrom_action).unsqueeze(0)], dim=0)

            action_probs = head(input_to_head)

            # Add restriction
            for value in range(1, 5):  # Consider actions 1,2,3,4
                if total_value + value >= 8:
                    action_probs[value - 1] = 0

            action = torch.argmax(action_probs).unsqueeze(0)
            real_action = action_map[action]
            actions.append(real_action)
            total_value += real_action

        return [a for a in actions]


def main():
    state_dim = 10
    action_dim = 4
    actor = AutoregressiveActor(state_dim, action_dim)
    for _ in range(1000):
        actions = actor.act()
        if sum(actions)>8:
            print(f"Actions chosen: {actions}")

if __name__ == '__main__':
    main()
