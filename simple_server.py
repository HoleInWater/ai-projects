#!/usr/bin/env python3
"""
Simplified server with sync initialization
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

# Add project to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import config


# ============================================================================
# Simple Mock Controller for Testing (no browser needed)
# ============================================================================
class MockController:
    """Mock controller that generates fake game frames for testing"""
    def __init__(self):
        self.score = 0
        self.frame_count = 0
        self.is_running = False
        
    def initialize(self):
        self.is_running = True
        print("Mock controller initialized")
        
    def get_frame(self):
        """Generate a fake game frame"""
        # Create a simple gradient frame
        self.frame_count += 1
        frame = np.random.randint(0, 256, (84, 84), dtype=np.uint8)
        return frame
    
    def get_state(self):
        """Get fake game state"""
        self.score += np.random.randint(0, 3)
        return {
            'score': self.score,
            'crashed': False
        }
    
    def perform_action(self, action):
        pass
    
    def close(self):
        self.is_running = False


# ============================================================================
# Training State
# ============================================================================
class TrainingState:
    def __init__(self):
        self.controller: Optional[MockController] = None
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

state = TrainingState()


# ============================================================================
# FastAPI App
# ============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Server ready!")
    yield
    if state.controller:
        state.controller.close()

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
            aspect-ratio: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2rem;
            color: #666;
        }
        .game-view img {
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
                <img id="gameFrame" style="display:none" />
                <span id="placeholder">Click Start to begin</span>
            </div>
            <div class="chart-wrapper">
                <canvas id="scoreChart"></canvas>
            </div>
        </div>
        
        <div class="status" id="status">Ready</div>
    </div>
    
    <script>
        let ws = null;
        
        const scoreChart = new Chart(document.getElementById('scoreChart'), {
            type: 'line',
            data: { labels: [], datasets: [{ label: 'Score', data: [], borderColor: '#00d4ff' }] },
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
                    document.getElementById('placeholder').style.display = 'none';
                }
                
                if (data.score_history) {
                    scoreChart.data.labels = data.score_history.map((_, i) => i);
                    scoreChart.data.datasets[0].data = data.score_history;
                    scoreChart.update('none');
                }
                
                document.getElementById('status').textContent = data.status || 'Training...';
            }
        }
        
        async function startTraining() {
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
    if not state.is_training:
        state.is_training = True
        state.is_paused = False
        
        # Initialize mock controller
        if state.controller is None:
            state.controller = MockController()
            state.controller.initialize()
        
        asyncio.create_task(training_loop())
    
    return {"status": "started"}


@app.post("/api/stop")
async def stop_training():
    state.is_training = False
    return {"status": "stopped"}


@app.get("/api/stats")
async def get_stats():
    return state.stats


# ============================================================================
# Training Loop
# ============================================================================
async def training_loop():
    """Simple training loop that updates mock game state"""
    import cv2
    import io
    import base64
    
    while state.is_training:
        if state.is_paused:
            await asyncio.sleep(0.1)
            continue
        
        if state.controller:
            # Get game state
            game_state = state.controller.get_state()
            state.stats['current_score'] = game_state['score']
            state.stats['best_score'] = max(state.stats['best_score'], game_state['score'])
            state.stats['timesteps'] += 1
            
            # Every 10 timesteps, count as an episode
            if state.stats['timesteps'] % 10 == 0:
                state.stats['episode'] += 1
                state.training_history.append(state.stats['current_score'])
                if len(state.training_history) > 50:
                    state.training_history = state.training_history[-50:]
            
            # Generate frame
            frame = state.controller.get_frame()
            
            # Encode to base64
            _, buffer = cv2.imencode('.jpg', frame)
            frame_b64 = base64.b64encode(buffer).decode('utf-8')
            state.stats['frame'] = frame_b64
            state.stats['score_history'] = state.training_history
            state.stats['status'] = f'Training... (score: {state.stats["current_score"]})'
        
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
            await asyncio.sleep(0.2)
    except WebSocketDisconnect:
        pass


# ============================================================================
# Run Server
# ============================================================================
if __name__ == "__main__":
    print("Starting Snow Rider AI Server on http://localhost:3000")
    uvicorn.run(app, host="0.0.0.0", port=3000)
