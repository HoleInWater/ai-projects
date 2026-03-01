import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.settings import config
from trainer.model import SnowRiderPolicy, DQNetwork, ReplayBuffer


class RewardCalculator:
    def __init__(self):
        self.prev_score = 0
        self.prev_distance = 0
        self.prev_time = 0
        self.best_score = 0
        self.total_rewards_history = []
        self.current_episode_rewards = []
        
    def calculate_reward(self, state, action, next_state, score, distance, time_alive, speed, crashed, obstacle_near):
        reward = 0.0
        
        score_diff = score - self.prev_score
        if score_diff > 0:
            reward += score_diff * config.REWARD['SCORE_MULTIPLIER']
        
        reward += time_alive * config.REWARD['TIME_ALIVE_BONUS']
        
        if speed > 0:
            reward += speed * config.REWARD['SPEED_BONUS']
        
        if distance > self.prev_distance:
            reward += (distance - self.prev_distance) * config.REWARD['DISTANCE_BONUS']
        
        if obstacle_near:
            reward += config.REWARD['OBSTACLE_NEAR_PENALTY']
        
        if crashed:
            reward += config.REWARD['CRASH_PENALTY']
        
        if score > self.best_score:
            if self.best_score > 0:
                reward += config.REWARD['NEW_BEST_BONUS']
            self.best_score = score
        
        self.prev_score = score
        self.prev_distance = distance
        self.prev_time = time_alive
        
        self.current_episode_rewards.append(reward)
        
        return reward
    
    def get_episode_reward(self):
        if not self.current_episode_rewards:
            return 0.0
        return sum(self.current_episode_rewards)
    
    def reset_episode(self):
        total_reward = self.get_episode_reward()
        if total_reward != 0:
            self.total_rewards_history.append(total_reward)
        self.current_episode_rewards = []
        self.prev_score = 0
        self.prev_distance = 0
        self.prev_time = 0
    
    def get_avg_reward(self, last_n=100):
        if not self.total_rewards_history:
            return 0.0
        return np.mean(self.total_rewards_history[-last_n:])


class PPOTrainer:
    def __init__(self, state_shape, n_actions, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.n_actions = n_actions
        self.state_shape = state_shape
        
        from gymnasium import spaces
        obs_space = spaces.Box(low=0, high=255, shape=state_shape, dtype=np.uint8)
        
        self.policy = SnowRiderPolicy(
            obs_space,
            spaces.Discrete(n_actions),
            learning_rate=config.TRAINING['LEARNING_RATE'],
            n_steps=config.TRAINING['N_STEPS'],
            batch_size=config.TRAINING['BATCH_SIZE'],
            n_epochs=config.TRAINING['N_EPOCHS'],
            gamma=config.TRAINING['GAMMA'],
            gae_lambda=config.TRAINING['GAE_LAMBDA'],
            clip_range=config.TRAINING['CLIP_RANGE'],
            ent_coef=config.TRAINING['ENT_COEF'],
            vf_coef=config.TRAINING['VF_COEF'],
            max_grad_norm=config.TRAINING['MAX_GRAD_NORM'],
            device=self.device,
        )
        
        self.reward_calculator = RewardCalculator()
        
        self.total_timesteps = 0
        self.episode_count = 0
        self.generation = 1
        
        self.checkpoint_dir = Path(config.MODEL['CHECKPOINT_DIR'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.best_score = 0
        self.scores_history = []
        self.rewards_history = []
        
        self.load_existing_model()
    
    def load_existing_model(self):
        if config.MODEL['LOAD_EXISTING']:
            model_path = Path(config.MODEL['BEST_MODEL_PATH'])
            if model_path.exists():
                try:
                    self.policy = SnowRiderPolicy.load(str(model_path), device=self.device)
                    print(f"Loaded existing model from {model_path}")
                except Exception as e:
                    print(f"Could not load existing model: {e}")
    
    def select_action(self, state, training=True):
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, values, log_probs = self.policy.policy.evaluate_actions(state_tensor)
        
        if training:
            action = action.cpu().numpy()[0]
        else:
            action = action.argmax().cpu().numpy()
        
        return action
    
    def train_step(self, rollout_buffer):
        self.policy.train()
        rollout_buffer.compute_returns_and_advantage()
        
        metrics = self.policy.train()
        
        return metrics
    
    def save_model(self, path=None):
        if path is None:
            path = config.MODEL['BEST_MODEL_PATH']
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.policy.save(path)
    
    def save_checkpoint(self):
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{self.total_timesteps}.zip"
        self.save_model(str(checkpoint_path))
        return str(checkpoint_path)
    
    def update_metrics(self, score, reward):
        self.scores_history.append(score)
        self.rewards_history.append(reward)
        
        if score > self.best_score:
            self.best_score = score
            self.save_model()
    
    def get_stats(self):
        avg_score = np.mean(self.scores_history[-100:]) if self.scores_history else 0
        avg_reward = self.reward_calculator.get_avg_reward()
        
        return {
            'timesteps': self.total_timesteps,
            'episode': self.episode_count,
            'generation': self.generation,
            'best_score': self.best_score,
            'avg_score_100': avg_score,
            'avg_reward': avg_reward,
            'current_score': self.scores_history[-1] if self.scores_history else 0,
            'current_reward': self.rewards_history[-1] if self.rewards_history else 0,
        }


class DQNTrainer:
    def __init__(self, state_shape, n_actions, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.n_actions = n_actions
        self.state_shape = state_shape
        
        self.policy_net = DQNetwork(state_shape, n_actions).to(self.device)
        self.target_net = DQNetwork(state_shape, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.001)
        self.loss_fn = nn.MSELoss()
        
        self.memory = ReplayBuffer(100000, state_shape, n_actions)
        
        self.reward_calculator = RewardCalculator()
        
        self.total_timesteps = 0
        self.episode_count = 0
        self.generation = 1
        
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        self.target_update_freq = 1000
        self.batch_size = 64
        
        self.checkpoint_dir = Path(config.MODEL['CHECKPOINT_DIR'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.best_score = 0
        self.scores_history = []
        self.rewards_history = []
        
        self.load_existing_model()
    
    def load_existing_model(self):
        if config.MODEL['LOAD_EXISTING']:
            model_path = Path(config.MODEL['BEST_MODEL_PATH'])
            if model_path.exists():
                try:
                    checkpoint = torch.load(model_path, map_location=self.device)
                    self.policy_net.load_state_dict(checkpoint['policy_net'])
                    self.target_net.load_state_dict(checkpoint['target_net'])
                    self.optimizer.load_state_dict(checkpoint['optimizer'])
                    self.best_score = checkpoint.get('best_score', 0)
                    print(f"Loaded existing model from {model_path}")
                except Exception as e:
                    print(f"Could not load existing model: {e}")
    
    def select_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            action = q_values.argmax().item()
        
        return action
    
    def store_transition(self, state, action, reward, next_state, done):
        action_one_hot = np.zeros(self.n_actions)
        action_one_hot[action] = 1
        
        self.memory.add(state, action_one_hot, reward, next_state, done)
    
    def train_step(self):
        if self.memory.size < self.batch_size:
            return None
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        current_q = (self.policy_net(states) * actions).sum(dim=1, keepdim=True)
        
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1, keepdim=True)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        loss = self.loss_fn(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        if self.total_timesteps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return loss.item()
    
    def save_model(self, path=None):
        if path is None:
            path = config.MODEL['BEST_MODEL_PATH']
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'best_score': self.best_score,
            'epsilon': self.epsilon,
        }, path)
    
    def save_checkpoint(self):
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{self.total_timesteps}.pt"
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'best_score': self.best_score,
            'epsilon': self.epsilon,
            'timesteps': self.total_timesteps,
        }, checkpoint_path)
        return str(checkpoint_path)
    
    def update_metrics(self, score, reward):
        self.scores_history.append(score)
        self.rewards_history.append(reward)
        
        if score > self.best_score:
            self.best_score = score
            self.save_model()
    
    def get_stats(self):
        avg_score = np.mean(self.scores_history[-100:]) if self.scores_history else 0
        avg_reward = self.reward_calculator.get_avg_reward()
        
        return {
            'timesteps': self.total_timesteps,
            'episode': self.episode_count,
            'generation': self.generation,
            'best_score': self.best_score,
            'avg_score_100': avg_score,
            'avg_reward': avg_reward,
            'epsilon': self.epsilon,
            'current_score': self.scores_history[-1] if self.scores_history else 0,
            'current_reward': self.rewards_history[-1] if self.rewards_history else 0,
        }
