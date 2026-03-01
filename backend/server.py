import asyncio
import json
import base64
import io
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional
import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import config
from trainer.engine import PPOTrainer, DQNTrainer
from trainer.automation import SnowRiderController


class TrainingState:
    def __init__(self):
        self.controller: Optional[SnowRiderController] = None
        self.agent: Optional[PPOTrainer] = None
        self.is_training = False
        self.is_paused = False
        self.current_frame = None
        self.stats = {
            'timesteps': 0,
            'episode': 0,
            'generation': 1,
            'best_score': 0,
            'avg_score_100': 0,
            'avg_reward': 0,
            'current_score': 0,
            'current_reward': 0,
            'epsilon': 0,
        }
        self.training_history = []
        self.lock = asyncio.Lock()


state = TrainingState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Don't initialize AI agent on startup - do it lazily
    print("Server ready - AI agent will initialize on first training start")
    
    yield
    
    if state.controller:
        await state.controller.close()
        await state.controller.close()


app = FastAPI(title="Snow Rider 3D AI Trainer", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ActionRequest(BaseModel):
    action: int


class ConfigRequest(BaseModel):
    headless: bool = True
    algorithm: str = "dqn"


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Snow Rider 3D AI Trainer</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
                color: #fff;
                min-height: 100vh;
                padding: 20px;
            }
            .container { max-width: 1400px; margin: 0 auto; }
            h1 { 
                text-align: center; 
                margin-bottom: 30px;
                font-size: 2.5rem;
                background: linear-gradient(90deg, #00d4ff, #7b2ff7);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .controls {
                display: flex;
                justify-content: center;
                gap: 15px;
                margin-bottom: 30px;
                flex-wrap: wrap;
            }
            button {
                padding: 12px 30px;
                font-size: 1rem;
                border: none;
                border-radius: 8px;
                cursor: pointer;
                transition: all 0.3s ease;
                font-weight: 600;
            }
            .btn-start { background: #00d4ff; color: #1a1a2e; }
            .btn-stop { background: #ff4757; color: #fff; }
            .btn-pause { background: #ffa502; color: #1a1a2e; }
            button:hover { transform: translateY(-2px); box-shadow: 0 5px 20px rgba(0,212,255,0.3); }
            button:disabled { opacity: 0.5; cursor: not-allowed; }
            
            .stats-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }
            .stat-card {
                background: rgba(255,255,255,0.05);
                border-radius: 15px;
                padding: 20px;
                text-align: center;
                backdrop-filter: blur(10px);
                border: 1px solid rgba(255,255,255,0.1);
            }
            .stat-value { 
                font-size: 2rem; 
                font-weight: bold;
                color: #00d4ff;
            }
            .stat-label { 
                font-size: 0.9rem; 
                color: #aaa;
                margin-top: 5px;
            }
            
            .game-container {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 30px;
            }
            @media (max-width: 900px) {
                .game-container { grid-template-columns: 1fr; }
            }
            
            .game-view {
                background: rgba(0,0,0,0.3);
                border-radius: 15px;
                overflow: hidden;
                aspect-ratio: 16/9;
            }
            .game-view img {
                width: 100%;
                height: 100%;
                object-fit: contain;
            }
            
            .charts-container {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
                gap: 20px;
                margin-top: 30px;
            }
            .chart-wrapper {
                background: rgba(255,255,255,0.05);
                border-radius: 15px;
                padding: 20px;
            }
            
            .status-indicator {
                display: inline-block;
                width: 12px;
                height: 12px;
                border-radius: 50%;
                margin-right: 8px;
                animation: pulse 1.5s infinite;
            }
            .status-training { background: #00d4ff; }
            .status-paused { background: #ffa502; }
            .status-stopped { background: #ff4757; }
            
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.5; }
            }
            
            .actions-panel {
                background: rgba(255,255,255,0.05);
                border-radius: 15px;
                padding: 20px;
                margin-top: 20px;
            }
            .action-buttons {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 10px;
                max-width: 300px;
                margin: 0 auto;
            }
            .action-btn {
                padding: 15px;
                background: rgba(255,255,255,0.1);
                border: 2px solid transparent;
            }
            .action-btn:hover { border-color: #00d4ff; }
            .action-btn.active { background: #00d4ff; color: #1a1a2e; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🏂 Snow Rider 3D AI Trainer</h1>
            
            <div class="controls">
                <button class="btn-start" onclick="startTraining()">▶ Start</button>
                <button class="btn-pause" onclick="pauseTraining()" id="pauseBtn">⏸ Pause</button>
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
                    <div class="stat-value" id="avgScore">0</div>
                    <div class="stat-label">Avg Score (100)</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="episode">0</div>
                    <div class="stat-label">Episode</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="timesteps">0</div>
                    <div class="stat-label">Timesteps</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="generation">1</div>
                    <div class="stat-label">Generation</div>
                </div>
            </div>
            
            <div class="game-container">
                <div class="game-view">
                    <img id="gameFrame" src="" alt="Game View" />
                </div>
                <div>
                    <div class="charts-container">
                        <div class="chart-wrapper">
                            <canvas id="scoreChart"></canvas>
                        </div>
                        <div class="chart-wrapper">
                            <canvas id="rewardChart"></canvas>
                        </div>
                    </div>
                    <div class="actions-panel">
                        <h3 style="text-align: center; margin-bottom: 15px;">Manual Controls</h3>
                        <div class="action-buttons">
                            <button class="action-btn" onclick="sendAction(1)">↑ Jump</button>
                            <button class="action-btn" onclick="sendAction(2)">← Left</button>
                            <button class="action-btn" onclick="sendAction(3)">Right →</button>
                        </div>
                    </div>
                </div>
            </div>
            
            <div style="text-align: center; margin-top: 20px;">
                <span class="status-indicator status-stopped" id="statusIndicator"></span>
                <span id="statusText">Ready</span>
            </div>
        </div>
        
        <script>
            let ws = null;
            let reconnectAttempts = 0;
            const maxReconnectAttempts = 10;
            
            const scoreChart = new Chart(document.getElementById('scoreChart'), {
                type: 'line',
                data: { labels: [], datasets: [{ label: 'Score', data: [], borderColor: '#00d4ff', tension: 0.4 }] },
                options: { 
                    responsive: true, 
                    plugins: { legend: { labels: { color: '#fff' } } },
                    scales: { x: { ticks: { color: '#fff' } }, y: { ticks: { color: '#fff' } } }
                }
            });
            
            const rewardChart = new Chart(document.getElementById('rewardChart'), {
                type: 'line',
                data: { labels: [], datasets: [{ label: 'Reward', data: [], borderColor: '#7b2ff7', tension: 0.4 }] },
                options: { 
                    responsive: true, 
                    plugins: { legend: { labels: { color: '#fff' } } },
                    scales: { x: { ticks: { color: '#fff' } }, y: { ticks: { color: '#fff' } } }
                }
            });
            
            function connect() {
                ws = new WebSocket(`ws://${location.host}/ws`);
                
                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    updateDashboard(data);
                };
                
                ws.onclose = () => {
                    if (reconnectAttempts < maxReconnectAttempts) {
                        reconnectAttempts++;
                        setTimeout(connect, 2000);
                    }
                };
                
                ws.onerror = () => {
                    console.error('WebSocket error');
                };
            }
            
            function updateDashboard(data) {
                if (data.type === 'stats') {
                    document.getElementById('currentScore').textContent = data.current_score || 0;
                    document.getElementById('bestScore').textContent = data.best_score || 0;
                    document.getElementById('avgScore').textContent = Math.round(data.avg_score_100 || 0);
                    document.getElementById('episode').textContent = data.episode || 0;
                    document.getElementById('timesteps').textContent = data.timesteps || 0;
                    document.getElementById('generation').textContent = data.generation || 1;
                    
                    if (data.frame) {
                        document.getElementById('gameFrame').src = 'data:image/jpeg;base64,' + data.frame;
                    }
                    
                    updateCharts(data);
                } else if (data.type === 'status') {
                    updateStatus(data.status);
                }
            }
            
            function updateCharts(data) {
                if (data.score_history && data.score_history.length > 0) {
                    const labels = data.score_history.map((_, i) => i);
                    scoreChart.data.labels = labels;
                    scoreChart.data.datasets[0].data = data.score_history;
                    scoreChart.update('none');
                }
                
                if (data.reward_history && data.reward_history.length > 0) {
                    const labels = data.reward_history.map((_, i) => i);
                    rewardChart.data.labels = labels;
                    rewardChart.data.datasets[0].data = data.reward_history;
                    rewardChart.update('none');
                }
            }
            
            function updateStatus(status) {
                const indicator = document.getElementById('statusIndicator');
                const text = document.getElementById('statusText');
                
                indicator.className = 'status-indicator';
                if (status === 'training') {
                    indicator.classList.add('status-training');
                    text.textContent = 'Training...';
                } else if (status === 'paused') {
                    indicator.classList.add('status-paused');
                    text.textContent = 'Paused';
                } else {
                    indicator.classList.add('status-stopped');
                    text.textContent = 'Ready';
                }
            }
            
            async function startTraining() {
                await fetch('/api/start', { method: 'POST' });
            }
            
            async function pauseTraining() {
                const btn = document.getElementById('pauseBtn');
                if (btn.textContent === '⏸ Pause') {
                    await fetch('/api/pause', { method: 'POST' });
                    btn.textContent = '▶ Resume';
                } else {
                    await fetch('/api/resume', { method: 'POST' });
                    btn.textContent = '⏸ Pause';
                }
            }
            
            async function stopTraining() {
                await fetch('/api/stop', { method: 'POST' });
                document.getElementById('pauseBtn').textContent = '⏸ Pause';
            }
            
            async function sendAction(action) {
                await fetch('/api/action', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ action })
                });
            }
            
            connect();
        </script>
    </body>
    </html>
    """


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    if state.controller:
        try:
            while True:
                if state.is_training and not state.is_paused:
                    stats = state.agent.get_stats() if state.agent else {}
                    
                    frame_base64 = None
                    if state.controller:
                        try:
                            frame_base64 = await asyncio.wait_for(
                                state.controller.get_frame_base64(),
                                timeout=0.1
                            )
                        except asyncio.TimeoutError:
                            pass
                    
                    message = {
                        'type': 'stats',
                        **stats,
                        'score_history': state.training_history[-50:] if state.training_history else [],
                        'reward_history': [],
                        'frame': frame_base64,
                        'status': 'training' if state.is_training and not state.is_paused else 'paused'
                    }
                    
                    await websocket.send_json(message)
                
                await asyncio.sleep(config.SERVER['WS_UPDATE_INTERVAL'])
                
        except WebSocketDisconnect:
            pass


@app.post("/api/start")
async def start_training():
    if not state.is_training:
        state.is_training = True
        state.is_paused = False
        
        # Lazy initialization of AI agent (run in thread to avoid blocking)
        if state.agent is None:
            print("Initializing AI agent...")
            import threading
            def init_agent():
                state.agent = DQNTrainer(
                    state_shape=(config.OBS_STACK_SIZE, config.FRAME_WIDTH, config.FRAME_HEIGHT),
                    n_actions=6,
                    device='cpu'
                )
            thread = threading.Thread(target=init_agent)
            thread.start()
            thread.join()
            print("AI Agent initialized")
        
        if not state.controller:
            state.controller = SnowRiderController(headless=True)
            # Run browser init in executor
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: asyncio.run(state.controller.initialize()))
        
        asyncio.create_task(training_loop())
    
    return {"status": "started"}


@app.post("/api/pause")
async def pause_training():
    state.is_paused = True
    return {"status": "paused"}


@app.post("/api/resume")
async def resume_training():
    state.is_paused = False
    return {"status": "resumed"}


@app.post("/api/stop")
async def stop_training():
    state.is_training = False
    state.is_paused = False
    return {"status": "stopped"}


@app.post("/api/action")
async def perform_action(request: ActionRequest):
    if state.controller:
        await state.controller.perform_action(request.action)
    return {"status": "ok", "action": request.action}


@app.get("/api/stats")
async def get_stats():
    if state.agent:
        return state.agent.get_stats()
    return {"error": "Agent not initialized"}


async def training_loop():
    while state.is_training:
        if state.is_paused:
            await asyncio.sleep(0.1)
            continue
        
        if state.controller and state.agent:
            try:
                episode_reward, steps, score = await state.controller.run_episode(
                    state.agent,
                    max_steps=10000
                )
                
                state.training_history.append(score)
                
                if len(state.training_history) > 1000:
                    state.training_history = state.training_history[-1000:]
                
                if state.agent.total_timesteps % config.MODEL['SAVE_FREQ'] == 0:
                    state.agent.save_checkpoint()
                    
            except Exception as e:
                print(f"Training error: {e}")
                await asyncio.sleep(1)
        
        await asyncio.sleep(0.1)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.SERVER['HOST'], port=config.SERVER['PORT'])
