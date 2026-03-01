"""
Browser automation module using Playwright
"""
import asyncio
import logging
from typing import Optional, List, Dict, Any
from playwright.async_api import async_playwright, Browser, Page, Playwright

from config import BROWSER_CONFIG, SIMULATION_CONFIG

logger = logging.getLogger(__name__)


class BrowserManager:
    """Manages Playwright browser instances"""
    
    def __init__(self):
        self.playwright: Optional[Playwright] = None
        self.browser: Optional[Browser] = None
        self.pages: List[Page] = []
        self._lock = asyncio.Lock()
    
    async def start(self):
        """Initialize browser"""
        logger.info("Starting browser...")
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(
            headless=BROWSER_CONFIG["headless"]
        )
        logger.info("Browser started successfully")
    
    async def stop(self):
        """Close browser and cleanup"""
        logger.info("Stopping browser...")
        for page in self.pages:
            try:
                await page.close()
            except Exception as e:
                logger.warning(f"Error closing page: {e}")
        
        if self.browser:
            await self.browser.close()
        
        if self.playwright:
            await self.playwright.stop()
        
        logger.info("Browser stopped")
    
    async def new_page(self) -> Page:
        """Create new page"""
        async with self._lock:
            context = await self.browser.new_context(
                viewport=BROWSER_CONFIG["viewport"]
            )
            page = await context.new_page()
            page.set_default_timeout(BROWSER_CONFIG["timeout"])
            self.pages.append(page)
            return page
    
    async def close_page(self, page: Page):
        """Close specific page"""
        try:
            await page.close()
            if page in self.pages:
                self.pages.remove(page)
        except Exception as e:
            logger.warning(f"Error closing page: {e}")
    
    async def navigate_to(self, page: Page, url: str):
        """Navigate to URL"""
        logger.info(f"Navigating to {url}")
        await page.goto(url, wait_until="networkidle")
        logger.info("Page loaded")
    
    async def wait_for_element(self, page: Page, selector: str, timeout: int = 30000):
        """Wait for element to be visible"""
        return await page.wait_for_selector(selector, state="visible", timeout=timeout)
