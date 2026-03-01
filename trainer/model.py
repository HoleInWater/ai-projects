import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy
from config.settings import config


class CNNFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        
        n_input_channels = observation_space.shape[0]
        
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )
        
        with torch.no_grad():
            sample = torch.zeros(1, *observation_space.shape)
            n_flatten = self.cnn(sample).shape[1]
        
        self.fc = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )
    
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.fc(self.cnn(observations))


class SnowRiderPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs['features_extractor_class'] = CNNFeatureExtractor
        kwargs['features_extractor_kwargs'] = {'features_dim': 256}
        super().__init__(*args, **kwargs)


class DQNetwork(nn.Module):
    def __init__(self, state_shape, n_actions):
        super().__init__()
        n_input_channels = state_shape[0]
        
        self.conv = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        
        with torch.no_grad():
            sample = torch.zeros(1, *state_shape)
            conv_out_size = self.conv(sample).shape[1]
        
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        )
    
    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)


class ReplayBuffer:
    def __init__(self, capacity, state_shape, n_actions):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        
        self.states = torch.zeros((capacity, *state_shape), dtype=torch.float32)
        self.actions = torch.zeros((capacity, n_actions), dtype=torch.float32)
        self.rewards = torch.zeros((capacity, 1), dtype=torch.float32)
        self.next_states = torch.zeros((capacity, *state_shape), dtype=torch.float32)
        self.dones = torch.zeros((capacity, 1), dtype=torch.float32)
    
    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = torch.from_numpy(state).float()
        self.actions[self.ptr] = torch.from_numpy(action).float()
        self.rewards[self.ptr] = torch.tensor([[reward]], dtype=torch.float32)
        self.next_states[self.ptr] = torch.from_numpy(next_state).float()
        self.dones[self.ptr] = torch.tensor([[done]], dtype=torch.float32)
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size):
        indices = torch.randint(0, self.size, (batch_size,))
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices]
        )


class PrioritizedReplayBuffer:
    def __init__(self, capacity, state_shape, n_actions, alpha=0.6):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.alpha = alpha
        
        self.states = torch.zeros((capacity, *state_shape), dtype=torch.float32)
        self.actions = torch.zeros((capacity, n_actions), dtype=torch.float32)
        self.rewards = torch.zeros((capacity, 1), dtype=torch.float32)
        self.next_states = torch.zeros((capacity, *state_shape), dtype=torch.float32)
        self.dones = torch.zeros((capacity, 1), dtype=torch.float32)
        
        self.priorities = torch.zeros((capacity, 1), dtype=torch.float32)
    
    def add(self, state, action, reward, next_state, done, td_error=1.0):
        self.states[self.ptr] = torch.from_numpy(state).float()
        self.actions[self.ptr] = torch.from_numpy(action).float()
        self.rewards[self.ptr] = torch.tensor([[reward]], dtype=torch.float32)
        self.next_states[self.ptr] = torch.from_numpy(next_state).float()
        self.dones[self.ptr] = torch.tensor([[done]], dtype=torch.float32)
        
        max_priority = self.priorities[:self.size].max().item() if self.size > 0 else 1.0
        self.priorities[self.ptr] = abs(td_error) + 1e-5
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size, beta=0.4):
        indices = torch.randint(0, self.size, (batch_size,))
        
        probs = self.priorities[:self.size] / self.priorities[:self.size].sum()
        indices = torch.multinomial(probs.squeeze(), batch_size, replacement=False)
        
        weights = (self.size * probs[indices]).pow(-beta)
        weights = weights / weights.max()
        
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            weights,
            indices
        )
