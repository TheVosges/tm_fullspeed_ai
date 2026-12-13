import torch
import torch.nn as nn
import torch.optim as optim
from tmrl.network import Network
from tmrl.env import get_env
from tmrl.actor import Actor
from tmrl.util import run

# Define the Actor class
class MyActor(Actor):
    def __init__(self):
        super().__init__()
        self.network = Network(input_dim=(22,), output_dim=1)  # assuming 22 features as input
        self.optimizer = optim.Adam(self.network.parameters(), lr=0.01)

    def get_action(self, obs):
        obs = torch.tensor(obs, dtype=torch.float32)
        logits = self.network(obs)
        action = torch.sigmoid(logits) > 0.5  # sigmoid for binary classification
        return int(action)  # convert boolean to int (0 or 1)

    def update(self, reward, done):
        # Update your network based on the reward and whether the episode is done
        pass

# Main function to setup the environment and run the training
def main():
    env = get_env()
    actor = MyActor()

    run(env, actor)  # this function will handle the training loop

if __name__ == "__main__":
    main()
