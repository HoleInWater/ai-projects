import asyncio
import base64
import io
import json
import time
import re
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
import cv2

try:
    from playwright.async_api import async_playwright, Browser, Page, Frame
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False

import pytesseract
from config.settings import config


class GameState:
    def __init__(self):
        self.score = 0
        self.distance = 0
        self.speed = 0
        self.crashed = False
        self.time_alive = 0
        self.obstacle_near = False
        self.last_action = 0
        self.frame = None


class SnowRiderController:
    def __init__(self, headless: bool = True):
        self.headless = headless
        self.browser: Optional[Browser] = None
        self.page: Optional[Page] = None
        self.game_frame: Optional[Frame] = None
        
        self.game_state = GameState()
        self.last_score = 0
        self.game_start_time = 0
        
        self.is_running = False
        self.action_callback = None
        
        self.frame_buffer = []
        self.max_buffer_size = config.OBS_STACK_SIZE
        
        self.action_key_map = {
            0: None,
            1: 'Space',
            2: 'ArrowLeft',
            3: 'ArrowRight',
            4: ['ArrowLeft', 'Space'],
            5: ['ArrowRight', 'Space'],
        }
    
    async def initialize(self):
        if not PLAYWRIGHT_AVAILABLE:
            raise RuntimeError("Playwright is not installed. Run: pip install playwright && playwright install chromium")
        
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.firefox.launch(
            headless=self.headless,
            args=['--disable-blink-features=AutomationControlled']
        )
        
        context = await self.browser.new_context(
            viewport={'width': config.WINDOW_WIDTH, 'height': config.WINDOW_HEIGHT}
        )
        
        self.page = await context.new_page()
        await self.page.goto(config.GAME_URL)
        
        await self.page.wait_for_load_state('networkidle')
        
        await asyncio.sleep(2)
        
        await self._inject_game_detection()
        
        await self._start_game()
    
    async def _inject_game_detection(self):
        detection_script = """
        window.gameState = {
            score: 0,
            crashed: false,
            gameFrame: null
        };
        
        window.getGameScore = function() {
            // Try multiple selectors for score
            const scoreElements = document.querySelectorAll('[class*="score"], #score, .score, #Score');
            for (const el of scoreElements) {
                const text = el.innerText || el.textContent;
                const match = text.match(/\\d+/);
                if (match) return parseInt(match[0]);
            }
            
            // Try canvas
            const canvases = document.querySelectorAll('canvas');
            for (const canvas of canvases) {
                if (canvas.width > 100 && canvas.height > 100) {
                    return window.gameState.score;
                }
            }
            
            return window.gameState.score;
        };
        
        window.isCrashed = function() {
            // Check for game over screen
            const gameOverTexts = document.querySelectorAll('[class*="gameover"], [class*="game-over"], #gameOver');
            for (const el of gameOverTexts) {
                if (el.offsetParent !== null) {
                    return true;
                }
            }
            return window.gameState.crashed;
        };
        
        // Try to find game iframe
        window.findGameFrame = function() {
            const iframes = document.querySelectorAll('iframe');
            for (const iframe of iframes) {
                if (iframe.src.includes('hoodamath') || iframe.src.includes('snowrider')) {
                    return iframe;
                }
            }
            return iframes[0] || null;
        };
        """
        await self.page.evaluate(detection_script)
    
    async def _start_game(self):
        """Start the game by pressing space or clicking"""
        # Try multiple times to start the game
        for attempt in range(5):
            start_script = """
            async () => {
                // Try clicking on the game area first
                const gameArea = document.querySelector('iframe');
                if (gameArea) {
                    // Try to focus and press space in the iframe
                    try {
                        gameArea.contentWindow.focus();
                        gameArea.contentWindow.dispatchEvent(new KeyboardEvent('keydown', {key: ' ', code: 'Space', bubbles: true}));
                        setTimeout(() => {
                            gameArea.contentWindow.dispatchEvent(new KeyboardEvent('keyup', {key: ' ', code: 'Space', bubbles: true}));
                        }, 200);
                    } catch(e) {}
                }
                
                // Also try on main document
                document.dispatchEvent(new KeyboardEvent('keydown', {key: ' ', code: 'Space'}));
                setTimeout(() => {
                    document.dispatchEvent(new KeyboardEvent('keyup', {key: ' ', code: 'Space'}));
                }, 200);
                
                // Try clicking start buttons
                const buttons = document.querySelectorAll('button, [class*="start"], #start, [class*="play"]');
                for (const btn of buttons) {
                    if (btn.offsetParent !== null && btn.innerText.toLowerCase().match(/start|play|begin/)) {
                        btn.click();
                    }
                }
            }
            """
            await self.page.evaluate(start_script)
            await asyncio.sleep(1)
        
        # Wait for game to actually start
        await asyncio.sleep(3)
        
        self.game_start_time = time.time()
        self.last_score = 0
        print(f"Game started at {self.game_start_time}")
    
    async def capture_frame(self) -> Optional[np.ndarray]:
        try:
            frame_data = await self.page.screenshot()
            
            img = cv2.imdecode(np.frombuffer(frame_data, np.uint8), cv2.IMREAD_COLOR)
            
            if img is None:
                return None
            
            # Return larger color image for display
            img = cv2.resize(img, (640, 360))
            
            return img
        except Exception as e:
            print(f"Error capturing frame: {e}")
            return None
    
    async def get_display_frame(self) -> Optional[np.ndarray]:
        """Get a smaller grayscale frame for AI processing"""
        try:
            frame_data = await self.page.screenshot()
            
            img = cv2.imdecode(np.frombuffer(frame_data, np.uint8), cv2.IMREAD_COLOR)
            
            if img is None:
                return None
            
            # Resize for AI (grayscale)
            img = cv2.resize(img, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            return gray
        except Exception as e:
            print(f"Error capturing frame: {e}")
            return None
    
    async def get_game_state(self) -> Dict[str, Any]:
        # Time alive
        time_alive = time.time() - self.game_start_time
        
        # Check for game over using JavaScript to look for game over text
        try:
            crashed = await self.page.evaluate("""
                () => {
                    const text = document.body.innerText.toLowerCase();
                    return text.includes('game over') || text.includes('gameover') || 
                           text.includes('crashed') || text.includes('try again');
                }
            """)
        except:
            crashed = False
        
        # Score = time alive in seconds (directly matches game flow)
        score = int(time_alive)
        
        return {'score': score, 'crashed': crashed, 'time_alive': time_alive}
    
    async def perform_action(self, action: int):
        self.game_state.last_action = action
        
        key = self.action_key_map.get(action)
        
        if key is None:
            return
        
        keys = key if isinstance(key, list) else [key]
        
        for k in keys:
            await self.page.keyboard.down(k)
        
        await asyncio.sleep(0.05)
        
        for k in keys:
            await self.page.keyboard.up(k)
    
    async def get_observation(self) -> Optional[np.ndarray]:
        frame = await self.capture_frame()
        
        if frame is None:
            return None
        
        self.frame_buffer.append(frame)
        
        if len(self.frame_buffer) > self.max_buffer_size:
            self.frame_buffer.pop(0)
        
        while len(self.frame_buffer) < self.max_buffer_size:
            self.frame_buffer.insert(0, self.frame_buffer[0] if self.frame_buffer else frame)
        
        obs = np.stack(self.frame_buffer, axis=0)
        
        return obs
    
    async def restart_game(self):
        self.frame_buffer = []
        self.game_start_time = time.time()
        self.last_score = 0
        
        # Wait for game to restart and get a fresh start
        await asyncio.sleep(1)
        
        # Try to start the game
        for attempt in range(5):
            start_script = """
            async () => {
                // Try clicking on the game area first
                const gameArea = document.querySelector('iframe');
                if (gameArea) {
                    try {
                        gameArea.contentWindow.focus();
                        gameArea.contentWindow.dispatchEvent(new KeyboardEvent('keydown', {key: ' ', code: 'Space', bubbles: true}));
                        setTimeout(() => {
                            gameArea.contentWindow.dispatchEvent(new KeyboardEvent('keyup', {key: ' ', code: 'Space', bubbles: true}));
                        }, 200);
                    } catch(e) {}
                }
                
                document.dispatchEvent(new KeyboardEvent('keydown', {key: ' ', code: 'Space'}));
                setTimeout(() => {
                    document.dispatchEvent(new KeyboardEvent('keyup', {key: ' ', code: 'Space'}));
                }, 200);
                
                const buttons = document.querySelectorAll('button, [class*="start"], #start, [class*="play"]');
                for (const btn of buttons) {
                    if (btn.offsetParent !== null && btn.innerText.toLowerCase().match(/start|play|begin|restart|again/)) {
                        btn.click();
                    }
                }
            }
            """
            await self.page.evaluate(start_script)
            await asyncio.sleep(1)
        
        await asyncio.sleep(3)
        print(f"Game restarted at {self.game_start_time}")
        
        while self.is_running and steps < max_steps:
            obs = await self.get_observation()
            
            if obs is None:
                await asyncio.sleep(0.1)
                continue
            
            action = agent.select_action(obs, training=True)
            
            await self.perform_action(action)
            
            await asyncio.sleep(0.05)
            
            game_state = await self.get_game_state()
            
            next_obs = await self.get_observation()
            
            if next_obs is None:
                next_obs = obs
            
            score = game_state.get('score', 0)
            crashed = game_state.get('crashed', False)
            
            reward = 0
            if score > self.last_score:
                reward += (score - self.last_score)
            
            if crashed:
                reward -= 10
            
            self.last_score = score
            
            if hasattr(agent, 'memory') and hasattr(agent, 'store_transition'):
                agent.store_transition(obs, action, reward, next_obs, crashed)
                
                if hasattr(agent, 'train_step'):
                    agent.train_step()
            
            episode_reward += reward
            steps += 1
            agent.total_timesteps += 1
            
            if crashed:
                self.is_running = False
                agent.episode_count += 1
                agent.update_metrics(score, episode_reward)
                
                await asyncio.sleep(1)
                break
        
        return episode_reward, steps, score
    
    async def get_frame_base64(self) -> Optional[str]:
        try:
            frame = await self.capture_frame()
            if frame is None:
                return None
            
            _, buffer = cv2.imencode('.jpg', frame)
            return base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            return None
