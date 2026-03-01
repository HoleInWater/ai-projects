"""
Parallel simulation runner for improved performance
"""
import asyncio
import logging
import sys
from typing import List, Dict, Any
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

from browser_manager import BrowserManager
from slider_detector import SliderDetector
from combination_generator import CombinationGenerator
from result_scraper import ResultScraper
from data_store import DataStore
from config import TARGET_URL, BATCH_CONFIG

logger = logging.getLogger(__name__)


class ParallelRunner:
    """Runs simulations in parallel using multiple browser instances"""
    
    def __init__(self, num_workers: int = 2):
        self.num_workers = num_workers
        self.browser_managers: List[BrowserManager] = []
        self.data_store = DataStore()
        
    async def start_browsers(self):
        """Start multiple browser instances"""
        logger.info(f"Starting {self.num_workers} browser instances...")
        
        for i in range(self.num_workers):
            bm = BrowserManager()
            await bm.start()
            page = await bm.new_page()
            await bm.navigate_to(page, TARGET_URL)
            
            # Click start button
            try:
                start_btn = await page.wait_for_selector("#start", timeout=10000)
                if start_btn:
                    await start_btn.click()
                    await asyncio.sleep(1)
                    
                skip_btn = await page.query_selector("#skip_btn")
                if skip_btn:
                    await skip_btn.click()
            except Exception as e:
                logger.warning(f"Error initializing browser {i}: {e}")
            
            self.browser_managers.append(bm)
        
        logger.info(f"Started {len(self.browser_managers)} browsers")
    
    async def run_parallel(self, combinations: List[Dict[str, float]]):
        """Run combinations in parallel across browsers"""
        if not self.browser_managers:
            await self.start_browsers()
        
        # Create tasks for each browser
        tasks = []
        for i, combo in enumerate(combinations):
            browser_idx = i % self.num_workers
            page = self.browser_managers[browser_idx].pages[0]
            
            task = self._run_on_browser(page, combo, i)
            tasks.append(task)
        
        # Run all tasks concurrently
        await asyncio.gather(*tasks)
    
    async def _run_on_browser(self, page, combination: Dict[str, float], index: int):
        """Run single simulation on specific browser"""
        try:
            # Detect sliders first time
            if not hasattr(self, '_sliders'):
                detector = SliderDetector(page)
                self._sliders = await detector.detect_all_sliders()
            
            # Set slider values
            detector = SliderDetector(page)
            for name, value in combination.items():
                slider = next((s for s in self._sliders if s.name == name), None)
                if slider:
                    await detector.set_slider_value(slider, value)
            
            # Wait and scrape
            await asyncio.sleep(5)
            scraper = ResultScraper(page)
            results = await scraper.scrape_results()
            
            # Save result
            await self.data_store.save_result(combination, results)
            
            logger.info(f"Completed {index + 1}")
            
        except Exception as e:
            logger.error(f"Error on browser: {e}")
    
    async def stop_browsers(self):
        """Stop all browsers"""
        for bm in self.browser_managers:
            await bm.stop()
        logger.info("All browsers stopped")


async def main_parallel():
    """Main entry for parallel runner"""
    logger.info("Starting parallel simulation runner...")
    
    runner = ParallelRunner(num_workers=BATCH_CONFIG["parallel_browsers"])
    
    try:
        await runner.start_browsers()
        
        # Generate combinations
        # Note: Need to initialize sliders first
        page = runner.browser_managers[0].pages[0]
        detector = SliderDetector(page)
        sliders = await detector.detect_all_sliders()
        
        gen = CombinationGenerator(sliders)
        
        # Run in batches
        for batch in gen.generate_batches(BATCH_CONFIG["batch_size"]):
            await runner.run_parallel(batch)
            logger.info(f"Completed batch of {len(batch)}")
            
    finally:
        await runner.stop_browsers()


if __name__ == "__main__":
    asyncio.run(main_parallel())
