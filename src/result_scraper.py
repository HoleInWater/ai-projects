"""
Result scraping module - extracts simulation results and graph data
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional
from playwright.async_api import Page
import base64

logger = logging.getLogger(__name__)


class ResultScraper:
    """Scrapes simulation results from the page"""
    
    def __init__(self, page: Page):
        self.page = page
    
    async def wait_for_simulation(self, duration_ms: int = 5000):
        """Wait for simulation to complete"""
        await asyncio.sleep(duration_ms / 1000)
    
    async def scrape_results(self) -> Dict[str, Any]:
        """Scrape all results from the simulation"""
        results = {
            "timestamp": asyncio.get_event_loop().time(),
        }
        
        try:
            # Get graph canvas data
            graph_data = await self._get_graph_data()
            results["graph_data"] = graph_data
            
            # Get final population value
            final_pop = await self._get_final_population()
            results["final_population"] = final_pop
            
            # Get stage information
            stage_info = await self._get_stage_info()
            results["stage_info"] = stage_info
            
            # Get current slider values
            current_values = await self._get_current_slider_values()
            results["slider_values"] = current_values
            
            logger.info(f"Scraped results: final_pop={final_pop}")
            
        except Exception as e:
            logger.error(f"Error scraping results: {e}")
            results["error"] = str(e)
        
        return results
    
    async def _get_graph_data(self) -> Optional[Dict[str, Any]]:
        """Extract graph data from canvas"""
        try:
            # Get graph canvas
            graph_canvas = await self.page.query_selector("#graph")
            if not graph_canvas:
                return None
            
            # Try to get canvas data URL
            data_url = await self.page.evaluate("""
                () => {
                    const canvas = document.getElementById('graph');
                    if (canvas) {
                        return canvas.toDataURL('image/png');
                    }
                    return null;
                }
            """)
            
            # Try to get raw data if available
            raw_data = await self.page.evaluate("""
                () => {
                    // Try to get population data from the model
                    if (window.fisheryModel && window.fisheryModel.populationData) {
                        return window.fisheryModel.populationData;
                    }
                    return null;
                }
            """)
            
            return {
                "image": data_url[:100] + "..." if data_url else None,  # Truncate for storage
                "raw_data": raw_data
            }
        except Exception as e:
            logger.warning(f"Error getting graph data: {e}")
            return None
    
    async def _get_final_population(self) -> Optional[float]:
        """Get final population value"""
        try:
            # Try to get from canvas text or model
            pop_value = await self.page.evaluate("""
                () => {
                    // Try getting from model
                    if (window.fisheryModel) {
                        const stages = window.fisheryModel.stages;
                        if (stages && stages.length > 0) {
                            const currentStage = stages[stages.length - 1];
                            return currentStage.population || null;
                        }
                    }
                    return null;
                }
            """)
            
            if pop_value is None:
                # Try reading from DOM
                tank_scale = await self.page.query_selector("#tank_scale_cnt")
                if tank_scale:
                    text = await tank_scale.text_content()
                    # Parse "1 = 2000 tuna" format
                    if text:
                        import re
                        match = re.search(r'(\d+)\s*=\s*(\d+)', text)
                        if match:
                            return float(match.group(2))
            
            return float(pop_value) if pop_value else None
        except Exception as e:
            logger.warning(f"Error getting population: {e}")
            return None
    
    async def _get_stage_info(self) -> Dict[str, Any]:
        """Get current stage information"""
        try:
            stage_info = await self.page.evaluate("""
                () => {
                    const cards = document.querySelectorAll('.stage-card[data-stage]');
                    for (let card of cards) {
                        if (card.style.display !== 'none') {
                            return {
                                stage: card.getAttribute('data-stage'),
                                visible: true
                            };
                        }
                    }
                    return { stage: null, visible: false };
                }
            """)
            return stage_info
        except Exception as e:
            logger.warning(f"Error getting stage info: {e}")
            return {"stage": None, "visible": False}
    
    async def _get_current_slider_values(self) -> Dict[str, float]:
        """Get current slider values"""
        try:
            values = await self.page.evaluate("""
                () => {
                    const sliders = document.querySelectorAll('input[type="range"]');
                    const values = {};
                    for (let slider of sliders) {
                        const label = slider.getAttribute('aria-label') || 
                            slider.closest('.sliderParameter')?.querySelector('h4')?.textContent?.trim();
                        if (label) {
                            values[label] = parseFloat(slider.value);
                        }
                    }
                    return values;
                }
            """)
            return values
        except Exception as e:
            logger.warning(f"Error getting slider values: {e}")
            return {}
    
    async def capture_screenshot(self, path: str) -> bool:
        """Capture screenshot of current state"""
        try:
            await self.page.screenshot(path=path, full_page=True)
            return True
        except Exception as e:
            logger.error(f"Error capturing screenshot: {e}")
            return False
