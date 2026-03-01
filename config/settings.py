import os
import yaml
from pathlib import Path

CONFIG_PATH = Path(__file__).parent / "config.yaml"

class Config:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance
    
    def __init__(self):
        if not self._loaded:
            self._load_config()
            self._loaded = True
    
    def _load_config(self):
        if CONFIG_PATH.exists():
            with open(CONFIG_PATH, 'r') as f:
                data = yaml.safe_load(f)
        else:
            data = self._get_default_config()
        
        for key, value in data.items():
            setattr(self, key, value)
    
    def _get_default_config(self):
        return {
            'GAME_URL': 'https://www.hoodamath.com/games/snowrider3d.html',
            'WINDOW_WIDTH': 1280,
            'WINDOW_HEIGHT': 720,
            'FRAME_WIDTH': 84,
            'FRAME_HEIGHT': 84,
            'FRAME_SKIP': 4,
            'OBS_STACK_SIZE': 4,
            'TRAINING': {
                'TOTAL_TIMESTEPS': 1000000,
                'N_ENV': 4,
                'N_STEPS': 128,
                'BATCH_SIZE': 256,
                'N_EPOCHS': 10,
                'GAMMA': 0.99,
                'GAE_LAMBDA': 0.95,
                'CLIP_RANGE': 0.2,
                'ENT_COEF': 0.01,
                'VF_COEF': 0.5,
                'MAX_GRAD_NORM': 0.5,
                'LEARNING_RATE': 0.0003,
            },
            'REWARD': {
                'SCORE_MULTIPLIER': 1.0,
                'TIME_ALIVE_BONUS': 0.1,
                'SPEED_BONUS': 0.05,
                'DISTANCE_BONUS': 0.01,
                'NEW_BEST_BONUS': 100.0,
                'CRASH_PENALTY': -10.0,
                'OBSTACLE_NEAR_PENALTY': -0.1,
            },
            'MODEL': {
                'SAVE_FREQ': 10000,
                'CHECKPOINT_DIR': 'models/checkpoints',
                'BEST_MODEL_PATH': 'models/best_model.zip',
                'LOAD_EXISTING': True,
            },
            'SERVER': {
                'HOST': '0.0.0.0',
                'PORT': 3000,
                'WS_UPDATE_INTERVAL': 0.1,
            },
            'ACTIONS': {
                'NO_OP': 0,
                'JUMP': 1,
                'LEFT': 2,
                'RIGHT': 3,
                'JUMP_LEFT': 4,
                'JUMP_RIGHT': 5,
            }
        }

config = Config()
