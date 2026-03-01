"""
Configuration settings for Fishery Simulation Automation
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Create directories
for d in [DATA_DIR, LOGS_DIR, CHECKPOINTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Browser settings
BROWSER_CONFIG = {
    "headless": False,  # Set to False to see the browser
    "slow_mo": 50,  # ms between actions for stability
    "timeout": 30000,  # page timeout ms
    "viewport": {"width": 1920, "height": 1080},
}

# Simulation settings
SIMULATION_CONFIG = {
    "wait_after_set": 100,  # ms to wait after setting slider
    "simulation_duration": 10000,  # ms to wait for simulation (20 years sim time)
    "max_retries": 3,
    "retry_delay": 1000,  # ms
}

# Batch processing
BATCH_CONFIG = {
    "batch_size": 50,  # combinations per batch
    "checkpoint_interval": 10,  # save checkpoint every N runs
    "parallel_browsers": 2,  # number of parallel browser instances
}

# Data storage
DATA_FORMATS = ["csv", "json", "sqlite"]

# Slider step multipliers (to reduce total combinations)
# WARNING: Higher values = fewer combinations tested
STEP_MULTIPLIERS = {
    "0.1": 2,   # Test every 2nd step (0.0, 0.2, 0.4, ...)
    "0.05": 4,  # Test every 4th step (0.0, 0.2, 0.4, ...)
    "0.01": 10, # Test every 10th step
}

# Target URL
TARGET_URL = "https://labaids.s3.us-east-2.amazonaws.com/sgi-sims/fishery/index.html"
