# AI Projects

Collection of AI and Machine Learning projects including game AI and automation.

## Projects

### block-blast-ai/
AI agent for Block Blast game using reinforcement learning.

### ptcgp_ai/
AI agent for Pokemon Trading Card Game.

### snowrider-ai/
Deep reinforcement learning agent that plays Snow Rider 3D game.

### fishery_automation/
Automation system for fishery games using Playwright.

## Setup

Each project has its own requirements. Generally:

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# For Playwright-based projects
python -m playwright install chromium
```

## Individual Project Details

### Snow Rider AI
```bash
python backend/server.py
```
Then open http://localhost:3000

### Block Blast AI
```bash
python train_ai.py
```

### PTCGP AI
```bash
python ptcgp.py
```

### Fishery Automation
```bash
python -m src.main
```
