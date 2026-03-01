#!/usr/bin/env python3
"""
Server with REAL browser automation
"""
import asyncio
import json
import base64
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional
import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn
import cv2

import sys
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import config


# ============================================================================
# Training State
# ============================================================================
class TrainingState:
    def __init__(self):
        self.controller = None
        self.agent = None
        self.is_training = False
        self.is_paused = False
        self.stats = {
            'timesteps': 0,
            'episode': 0,
            'generation': 1,
            'best_score': 0,
            'avg_score_100': 0,
            'current_score': 0,
        }
        self.training_history = []
        self.lock = asyncio.Lock()
        self.browser_initialized = False

state = TrainingState()


# ============================================================================
# FastAPI App
# ============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Server ready! Go to http://localhost:3000 and click Start")
    yield
    if state.controller:
        await state.controller.close()

app = FastAPI(title="Snow Rider AI", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Dashboard HTML
# ============================================================================
DASHBOARD_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>Snow Rider 3D AI Trainer</title>
    <meta charset="utf-8">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', sans-serif; 
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            color: #fff;
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { 
            text-align: center; 
            margin-bottom: 20px;
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .controls {
            display: flex;
            justify-content: center;
            gap: 15px;
            margin-bottom: 20px;
        }
        button {
            padding: 12px 30px;
            font-size: 1rem;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
        }
        .btn-start { background: #00d4ff; color: #1a1a2e; }
        .btn-stop { background: #ff4757; color: #fff; }
        button:hover { transform: translateY(-2px); }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
            margin-bottom: 20px;
        }
        .stat-card {
            background: rgba(255,255,255,0.05);
            border-radius: 10px;
            padding: 15px;
            text-align: center;
        }
        .stat-value { font-size: 1.8rem; color: #00d4ff; }
        .stat-label { font-size: 0.85rem; color: #aaa; }
        
        .game-container {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        .game-view {
            background: #000;
            border-radius: 10px;
            aspect-ratio: 16/9;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .game-view img, .game-view canvas {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }
        
        .chart-wrapper {
            background: rgba(255,255,255,0.05);
            border-radius: 10px;
            padding: 15px;
        }
        
        .status {
            text-align: center;
            margin-top: 20px;
            color: #aaa;
        }
        .loading {
            color: #ffa502;
            font-size: 1.2rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🏂 Snow Rider 3D AI Trainer</h1>
        
        <div class="controls">
            <button class="btn-start" onclick="startTraining()">▶ Start</button>
            <button class="btn-stop" onclick="stopTraining()">⏹ Stop</button>
        </div>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value" id="currentScore">0</div>
                <div class="stat-label">Current Score</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" id="bestScore">0</div>
                <div class="stat-label">Best Score</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" id="episode">0</div>
                <div class="stat-label">Episode</div>
            </div>
        </div>
        
        <div class="game-container">
            <div class="game-view" id="gameView">
                <div id="loading" class="loading">Loading game...</div>
                <img id="gameFrame" style="display:none" />
            </div>
            <div class="chart-wrapper">
                <canvas id="scoreChart"></canvas>
            </div>
        </div>
        
        <div class="status" id="status">Ready - Click Start to begin</div>
    </div>
    
    <script>
        let ws = null;
        
        const scoreChart = new Chart(document.getElementById('scoreChart'), {
            type: 'line',
            data: { labels: [], datasets: [{ label: 'Score', data: [], borderColor: '#00d4ff', tension: 0.1 }] },
            options: { 
                responsive: true, 
                animation: false,
                scales: { 
                    x: { ticks: { color: '#fff' } }, 
                    y: { ticks: { color: '#fff' } } 
                }
            }
        });
        
        function connect() {
            ws = new WebSocket(`ws://${location.host}/ws`);
            
            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                updateDashboard(data);
            };
            
            ws.onclose = () => {
                setTimeout(connect, 2000);
            };
        }
        
        function updateDashboard(data) {
            if (data.current_score !== undefined) {
                document.getElementById('currentScore').textContent = data.current_score;
                document.getElementById('bestScore').textContent = data.best_score;
                document.getElementById('episode').textContent = data.episode;
                
                if (data.frame) {
                    document.getElementById('gameFrame').src = 'data:image/jpeg;base64,' + data.frame;
                    document.getElementById('gameFrame').style.display = 'block';
                    document.getElementById('loading').style.display = 'none';
                }
                
                if (data.score_history && data.score_history.length > 0) {
                    scoreChart.data.labels = data.score_history.map((_, i) => i);
                    scoreChart.data.datasets[0].data = data.score_history;
                    scoreChart.update('none');
                }
                
                document.getElementById('status').textContent = data.status || 'Training...';
            }
        }
        
        async function startTraining() {
            document.getElementById('status').textContent = 'Initializing browser...';
            await fetch('/api/start', { method: 'POST' });
        }
        
        async function stopTraining() {
            await fetch('/api/stop', { method: 'POST' });
        }
        
        connect();
    </script>
</body>
</html>
'''


@app.get("/")
async def get_root():
    return HTMLResponse(DASHBOARD_HTML)


# ============================================================================
# API Endpoints
# ============================================================================
@app.post("/api/start")
async def start_training():
    global state
    
    if state.is_training:
        return {"status": "already_running"}
    
    state.is_training = True
    state.is_paused = False
    
    # Import and initialize real controller
    if state.controller is None:
        print("Initializing browser...")
        
        # Import here to avoid issues
        from trainer.automation import SnowRiderController
        
        # Run in VISIBLE mode (not headless) so user can see it
        state.controller = SnowRiderController(headless=False)
        
        # Initialize in event loop
        try:
            await state.controller.initialize()
            print("Browser initialized!")
            state.browser_initialized = True
        except Exception as e:
            print(f"Browser init error: {e}")
            state.is_training = False
            return {"status": "error", "message": str(e)}
    
    # Start training loop
    asyncio.create_task(training_loop())
    
    return {"status": "started"}


@app.post("/api/stop")
async def stop_training():
    state.is_training = False
    if state.controller:
        await state.controller.close()
        state.controller = None
        state.browser_initialized = False
    return {"status": "stopped"}


@app.get("/api/stats")
async def get_stats():
    return state.stats


# ============================================================================
# Training Loop with REAL browser + Learning
# ============================================================================

# Simple Q-learning table (saves to file)
Q_TABLE_FILE = '/home/landonadams/snowrider-ai/models/q_table.json'

def load_q_table():
    """Load Q-table from file"""
    import os
    if os.path.exists(Q_TABLE_FILE):
        try:
            with open(Q_TABLE_FILE, 'r') as f:
                return json.load(f)
        except:
            pass
    return {}

def save_q_table(q_table):
    """Save Q-table to file"""
    import os
    os.makedirs(os.path.dirname(Q_TABLE_FILE), exist_ok=True)
    with open(Q_TABLE_FILE, 'w') as f:
        json.dump(q_table, f)

# Global Q-table
q_table = load_q_table()
print(f"Loaded Q-table with {len(q_table)} states")


async def training_loop():
    """Real training loop using browser automation with Q-learning"""
    
    global q_table
    
    episode_count = 0
    last_score = 0
    last_action = 0
    last_state = None
    
    # Learning parameters
    alpha = 0.1  # Learning rate
    gamma = 0.9  # Discount factor
    epsilon = 0.3  # Exploration rate
    
    while state.is_training:
        if state.is_paused or not state.browser_initialized:
            await asyncio.sleep(0.2)
            continue
        
        try:
            # Get game state
            game_state = await state.controller.get_game_state()
            
            # Use time survived as score
            score = int(game_state.get('time_alive', 0) * 10)
            crashed = game_state.get('crashed', False)
            current_time = game_state.get('time_alive', 0)
            
            state.stats['current_score'] = score
            state.stats['timesteps'] += 1
            
            # Get frame for AI observation
            frame = await state.controller.get_display_frame()
            
            # Create simple state from frame
            if frame is not None:
                small = cv2.resize(frame, (10, 10))
                state_key = str(small.flatten().tolist())
            else:
                state_key = "default"
            
            # Q-learning: choose action
            if np.random.random() < epsilon or state_key not in q_table:
                action = np.random.randint(0, 6)
            else:
                q_values = q_table.get(state_key, [0, 0, 0, 0, 0, 0])
                action = int(np.argmax(q_values))
            
            # Perform action
            await state.controller.perform_action(action)
            
            # Get reward
            reward = score - last_score
            last_score = score
            
            # Update Q-table
            if last_state is not None and last_state in q_table:
                q_values = q_table[last_state]
                current_q = q_values[last_action]
                max_next_q = max(q_table.get(state_key, [0, 0, 0, 0, 0, 0]))
                q_values[last_action] = current_q + alpha * (reward + gamma * max_next_q - current_q)
                q_table[last_state] = q_values
            
            q_table[state_key] = q_table.get(state_key, [0, 0, 0, 0, 0, 0])
            
            last_state = state_key
            last_action = action
            
            # Save Q-table periodically
            if state.stats['timesteps'] % 100 == 0:
                save_q_table(q_table)
            
            # Check for crash (time reset or crashed flag)
            # If we were playing (>50 score) and now score is very low, we crashed
            if state.stats['timesteps'] > 50 and score < 10 and last_score > 30:
                # Game ended - restart
                episode_count += 1
                state.stats['episode'] = episode_count
                
                final_score = last_score
                state.training_history.append(final_score)
                
                if final_score > state.stats['best_score']:
                    state.stats['best_score'] = final_score
                
                if len(state.training_history) > 100:
                    state.training_history = state.training_history[-100:]
                
                # Save model
                save_q_table(q_table)
                print(f"Episode {episode_count}: Score={final_score}, Best={state.stats['best_score']}")
                
                # Restart game immediately
                await state.controller.restart_game()
                last_score = 0
                last_state = None
                await asyncio.sleep(1)
                continue
            
            # Get frame for display
            frame = await state.controller.capture_frame()
            if frame is not None:
                # Resize to reasonable size
                frame_small = cv2.resize(frame, (480, 270))
                _, buffer = cv2.imencode('.jpg', frame_small)
                state.stats['frame'] = base64.b64encode(buffer).decode('utf-8')
            
            state.stats['score_history'] = state.training_history
            state.stats['status'] = f'Playing... Time: {current_time:.1f}s (Score: {score})'
            
        except Exception as e:
            print(f"Training error: {e}")
            state.stats['status'] = f'Error: {str(e)[:50]}'
        
        await asyncio.sleep(0.1)


# ============================================================================
# WebSocket
# ============================================================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        while True:
            message = {
                'type': 'stats',
                **state.stats,
            }
            await websocket.send_json(message)
            await asyncio.sleep(0.3)
    except WebSocketDisconnect:
        pass


# ============================================================================
# Run Server
# ============================================================================
if __name__ == "__main__":
    print("=" * 50)
    print("Snow Rider 3D AI Trainer")
    print("Using REAL browser automation")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=3000)
