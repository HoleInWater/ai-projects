"""
Main controller for Fishery Simulation Automation
"""
import asyncio
import logging
import sys
import time
from typing import Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime

from browser_manager import BrowserManager
from slider_detector import SliderDetector, SliderInfo
from combination_generator import CombinationGenerator
from result_scraper import ResultScraper
from data_store import DataStore
from checkpoint_manager import CheckpointManager
from config import (
    TARGET_URL, SIMULATION_CONFIG, BATCH_CONFIG,
    PROJECT_ROOT, DATA_DIR, LOGS_DIR
)

# Setup logging
def setup_logging():
    """Configure logging"""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.FileHandler(LOGS_DIR / 'fishery_automation.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


logger = setup_logging()


class SimulationController:
    """Main controller for running simulations"""
    
    def __init__(self):
        self.browser_manager = BrowserManager()
        self.data_store = DataStore(DATA_DIR)
        self.checkpoint_manager = CheckpointManager()
        
        self.sliders: List[SliderInfo] = []
        self.stage_sliders: Dict[int, List[SliderInfo]] = {}
        self.combination_generator: Optional[CombinationGenerator] = None
        self.total_combinations = 0
        self.completed_count = 0
        self.start_time = None
        self.failed_count = 0
        self.retry_count = 0
        
        self.page = None
        self.slider_detector = None
        self.current_stage = 1
    
    async def initialize(self):
        """Initialize browser and detect sliders"""
        logger.info("Initializing...")
        
        await self.browser_manager.start()
        self.page = await self.browser_manager.new_page()
        
        await self.browser_manager.navigate_to(self.page, TARGET_URL)
        
        # Click start button to get to main simulation
        await self._click_start_button()
        
        # Detect sliders
        self.slider_detector = SliderDetector(self.page)
        self.sliders = await self.slider_detector.detect_all_sliders()
        
        # Group sliders by stage
        self.stage_sliders = {}
        for slider in self.sliders:
            if slider.stage not in self.stage_sliders:
                self.stage_sliders[slider.stage] = []
            self.stage_sliders[slider.stage].append(slider)
        
        # Calculate total combinations per stage
        self.total_combinations = 0
        for stage, sliders in self.stage_sliders.items():
            gen = CombinationGenerator(sliders)
            count = gen.get_total_combinations()
            logger.info(f"Stage {stage}: {len(sliders)} sliders, {count} combinations")
            self.total_combinations += count
        
        logger.info(f"Found {len(self.sliders)} sliders across {len(self.stage_sliders)} stages")
        logger.info(f"Total combinations: {self.total_combinations}")
        
        # Check for existing progress
        await self._check_existing_progress()
    
    async def _click_start_button(self):
        """Click the start button to begin simulation"""
        try:
            # Wait for start button and click
            start_btn = await self.page.wait_for_selector("#start", timeout=10000)
            if start_btn:
                await start_btn.click()
                await asyncio.sleep(1)
                logger.info("Clicked start button")
            
            # Skip tutorial if present
            skip_btn = await self.page.query_selector("#skip_btn")
            if skip_btn:
                await skip_btn.click()
                await asyncio.sleep(0.5)
                logger.info("Skipped tutorial")
            
            # Start first scenario
            start_scenario = await self.page.query_selector("#start-first-scenario")
            if start_scenario:
                await start_scenario.click()
                await asyncio.sleep(1)
                logger.info("Started first scenario")
                
        except Exception as e:
            logger.warning(f"Error clicking start: {e}")
    
    async def _start_stage(self, stage: int):
        """Start a specific stage"""
        try:
            # Look for stage card button
            stage_btn = await self.page.query_selector(f'.stage-card[data-stage="{stage}"] button')
            if stage_btn:
                await stage_btn.click()
                await asyncio.sleep(2)
                logger.info(f"Started Stage {stage}")
                return True
        except Exception as e:
            logger.warning(f"Error starting stage {stage}: {e}")
        return False
    
    async def _check_existing_progress(self):
        """Check for existing progress and resume if possible"""
        checkpoint = self.checkpoint_manager.load_checkpoint()
        if checkpoint:
            self.completed_count = checkpoint.get('completed_count', 0)
            self.current_stage = checkpoint.get('current_stage', 1)
            logger.info(f"Resuming from stage {self.current_stage}, count: {self.completed_count}")
    
    async def run_simulations(self):
        """Run all simulations stage by stage"""
        if not self.stage_sliders:
            await self.initialize()
        
        self.start_time = time.time()
        
        logger.info(f"Starting {self.total_combinations} simulations across {len(self.stage_sliders)} stages...")
        
        try:
            # Process each stage
            for stage in sorted(self.stage_sliders.keys()):
                sliders = self.stage_sliders[stage]
                logger.info(f"Processing Stage {stage} with {len(sliders)} sliders...")
                
                # Start this stage
                await self._start_stage(stage)
                
                # Update slider detector reference for this stage
                self.slider_detector = SliderDetector(self.page)
                
                # Generate combinations for this stage
                gen = CombinationGenerator(sliders)
                stage_combinations = gen.get_total_combinations()
                
                logger.info(f"Stage {stage}: {stage_combinations} combinations")
                
                for combination in gen.generate_all():
                    combo_hash = CombinationGenerator.combination_hash(combination)
                    
                    # Check if already completed
                    if await self.data_store.combination_exists(combo_hash):
                        self.completed_count += 1
                        continue
                    
                    # Run simulation
                    success = await self._run_single_simulation(combination, combo_hash, stage)
                    
                    if success:
                        self.completed_count += 1
                    else:
                        self.failed_count += 1
                    
                    # Update progress periodically
                    if (self.completed_count + self.failed_count) % BATCH_CONFIG["checkpoint_interval"] == 0:
                        self._save_progress(combo_hash, stage)
                    
                    # Rate limiting
                    await asyncio.sleep(0.1)
                    
                    # Progress report
                    self._report_progress()
                
                logger.info(f"Completed Stage {stage}")
                
        except KeyboardInterrupt:
            logger.info("Interrupted by user, saving checkpoint...")
            self._save_progress(combo_hash if 'combo_hash' in dir() else None, stage)
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
            self._save_progress(combo_hash if 'combo_hash' in dir() else None, self.current_stage)
            raise
        finally:
            await self._finalize()
    
    async def _run_single_simulation(self, combination: Dict[str, float], combo_hash: str, stage: int) -> bool:
        """Run a single simulation with retry logic"""
        max_retries = SIMULATION_CONFIG["max_retries"]
        
        for attempt in range(max_retries):
            try:
                # Get sliders for current stage
                sliders = self.stage_sliders.get(stage, [])
                
                # Set slider values (quickly)
                for slider_name, value in combination.items():
                    slider = next((s for s in sliders if s.name == slider_name), None)
                    if slider:
                        await self.slider_detector.set_slider_value(slider, value)
                
                # Wait a moment for sliders to settle
                await asyncio.sleep(0.2)
                
                # Click play to start simulation
                try:
                    play_btn = await self.page.query_selector(".bottomButtonArea button")
                    if play_btn:
                        await play_btn.click()
                        logger.debug("Clicked play")
                except Exception as e:
                    logger.debug(f"Play click error: {e}")
                
                # Wait for simulation to complete - check if it turned to Reset button
                max_wait = SIMULATION_CONFIG["simulation_duration"] / 1000
                waited = 0
                while waited < max_wait:
                    await asyncio.sleep(1)
                    waited += 1
                    try:
                        btn = await self.page.query_selector(".bottomButtonArea button")
                        if btn:
                            text = (await btn.text_content() or "").strip()
                            if text == "Reset":
                                logger.debug(f"Simulation done after {waited}s - clicking Reset")
                                await btn.click()
                                await asyncio.sleep(0.5)
                                break
                            elif text == "Play":
                                # Already done or not started
                                break
                    except:
                        pass
                
                # Scrape results
                scraper = ResultScraper(self.page)
                results = await scraper.scrape_results()
                results['stage'] = stage
                
                # Save results
                logger.info(f"Result: {combination} -> pop={results.get('final_population')}")
                await self.data_store.save_result(combination, results)
                
                return True
                
            except Exception as e:
                logger.warning(f"Simulation failed (attempt {attempt + 1}/{max_retries}): {e}")
                self.retry_count += 1
                
                if attempt < max_retries - 1:
                    await asyncio.sleep(SIMULATION_CONFIG["retry_delay"] / 1000)
                    
                    # Try to reset simulation
                    try:
                        reset_btn = await self.page.query_selector("button:has-text('Reset')")
                        if reset_btn:
                            await reset_btn.click()
                            await asyncio.sleep(0.5)
                    except:
                        pass
        
        logger.error(f"Simulation failed after {max_retries} attempts: {combo_hash}")
        return False
    
    def _save_progress(self, last_hash: Optional[str], stage: int):
        """Save progress checkpoint"""
        progress = {
            "total_combinations": self.total_combinations,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "retry_count": self.retry_count,
            "current_stage": stage,
            "last_hash": last_hash,
            "percent_complete": (self.completed_count / self.total_combinations * 100) if self.total_combinations > 0 else 0,
            "elapsed_time": time.time() - self.start_time if self.start_time else 0
        }
        
        self.checkpoint_manager.save_progress(progress)
        
        state = {
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "current_stage": stage,
            "current_index": self.completed_count
        }
        self.checkpoint_manager.save_checkpoint(state)
    
    def _report_progress(self):
        """Report current progress"""
        if self.total_combinations == 0:
            return
        
        percent = (self.completed_count / self.total_combinations) * 100
        elapsed = time.time() - self.start_time if self.start_time else 0
        
        # Calculate ETA
        if self.completed_count > 0 and elapsed > 0:
            rate = self.completed_count / elapsed
            remaining = self.total_combinations - self.completed_count
            eta = remaining / rate if rate > 0 else 0
        else:
            eta = 0
        
        logger.info(
            f"Progress: {self.completed_count}/{self.total_combinations} ({percent:.2f}%) | "
            f"Failed: {self.failed_count} | "
            f"Retries: {self.retry_count} | "
            f"ETA: {self._format_time(eta)}"
        )
    
    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format seconds to human readable time"""
        if seconds < 60:
            return f"{int(seconds)}s"
        elif seconds < 3600:
            return f"{int(seconds / 60)}m"
        else:
            return f"{int(seconds / 3600)}h {int((seconds % 3600) / 60)}m"
    
    async def _finalize(self):
        """Finalize and cleanup"""
        logger.info("Finalizing...")
        
        # Save final progress
        self._save_progress(None, 0)
        
        # Print statistics
        stats = self.data_store.get_statistics()
        logger.info(f"Final Statistics: {stats}")
        
        # Close browser
        await self.browser_manager.stop()
        
        elapsed = time.time() - self.start_time if self.start_time else 0
        logger.info(f"Total time: {self._format_time(elapsed)}")
        logger.info("Done!")


async def main():
    """Main entry point"""
    controller = SimulationController()
    
    try:
        await controller.run_simulations()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise
    finally:
        await controller.browser_manager.stop()


if __name__ == "__main__":
    asyncio.run(main())
