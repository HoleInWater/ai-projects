"""
Slider detection and analysis module
"""
import logging
from typing import List, Dict, Any
from playwright.async_api import Page

logger = logging.getLogger(__name__)


class SliderInfo:
    """Information about a slider"""
    def __init__(self, name: str, min_val: float, max_val: float, step: float, 
                 selector: str, stage: int, slider_type: str = "range"):
        self.name = name
        self.min = min_val
        self.max = max_val
        self.step = step
        self.selector = selector
        self.stage = stage
        self.type = slider_type
        self.values: List[float] = []
    
    def get_values(self, multiplier: int = 1) -> List[float]:
        """Get all possible values for this slider"""
        values = []
        current = self.min
        count = 0
        while current <= self.max + 0.0001:  # Add tolerance for float comparison
            values.append(round(current, 10))
            current += self.step * multiplier
            count += 1
            if count > 1000:  # Safety limit
                break
        return values
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "min": self.min,
            "max": self.max,
            "step": self.step,
            "selector": self.selector,
            "stage": self.stage,
            "type": self.type
        }


class SliderDetector:
    """Detects and analyzes sliders on the page"""
    
    def __init__(self, page: Page):
        self.page = page
    
    async def detect_all_sliders(self) -> List[SliderInfo]:
        """Detect all sliders on the page dynamically"""
        logger.info("Detecting sliders...")
        
        sliders = []
        
        # Get all range input sliders - both visible and in cache
        range_sliders = await self.page.query_selector_all("#cache input[type='range'], .sliderGroupArea input[type='range'], #parametrizationArea input[type='range']")
        
        # Also get from visible areas
        visible_sliders = await self.page.query_selector_all(".sliderParameter input[type='range']")
        
        # Combine both
        all_slider_elements = range_sliders + visible_sliders
        
        for slider in all_slider_elements:
            try:
                # Get slider properties using JavaScript directly
                slider_data = await self.page.evaluate("""(el) => {
                    const parent = el.closest('.sliderParameter');
                    let stage = 1;
                    if (parent) {
                        const ds = parent.getAttribute('data-step');
                        if (ds) stage = parseInt(ds);
                    }
                    return {
                        ariaLabel: el.getAttribute('aria-label') || '',
                        min: parseFloat(el.getAttribute('min') || 0),
                        max: parseFloat(el.getAttribute('max') || 100),
                        step: parseFloat(el.getAttribute('step') || 1),
                        stage: stage,
                        name: parent ? (parent.querySelector('h4')?.textContent?.trim() || '') : ''
                    };
                }""", slider)
                
                aria_label = slider_data.get('aria_label', '')
                min_val = slider_data.get('min', 0)
                max_val = slider_data.get('max', 100)
                step = slider_data.get('step', 1)
                stage = slider_data.get('stage', 1)
                name = slider_data.get('name', aria_label)
                
                if not name:
                    name = aria_label
                
                # Create unique selector
                selector = f"input[aria-label='{name}']" if name else "input[type='range']"
                
                slider_info = SliderInfo(
                    name=name,
                    min_val=min_val,
                    max_val=max_val,
                    step=step,
                    selector=selector,
                    stage=stage,
                    slider_type="range"
                )
                
                # Avoid duplicates
                if not any(s.name == name and s.stage == stage for s in sliders):
                    sliders.append(slider_info)
                    logger.info(f"Found slider: {name} (stage {stage}) [{min_val}, {max_val}, step={step}]")
                
            except Exception as e:
                logger.warning(f"Error detecting slider: {e}")
        
        logger.info(f"Total sliders detected: {len(sliders)}")
        return sliders
    
    async def get_sliders_by_stage(self, stage: int) -> List[SliderInfo]:
        """Get sliders for a specific stage"""
        all_sliders = await self.detect_all_sliders()
        return [s for s in all_sliders if s.stage == stage]
    
    async def set_slider_value(self, slider: SliderInfo, value: float):
        """Set slider to specific value using JavaScript for reliability"""
        slider_name = slider.name
        await self.page.evaluate(f"""
            () => {{
                const sliders = document.querySelectorAll('input[type="range"]');
                for (let s of sliders) {{
                    if (s.getAttribute('aria-label') === '{slider_name}' || 
                        s.closest('.sliderParameter')?.querySelector('h4')?.textContent?.includes('{slider_name}')) {{
                        s.value = {value};
                        s.dispatchEvent(new Event('input', {{ bubbles: true }}));
                        s.dispatchEvent(new Event('change', {{ bubbles: true }}));
                        break;
                    }}
                }}
            }}
        """)
        await asyncio.sleep(0.1)
    
    async def get_slider_value(self, slider: SliderInfo) -> float:
        """Get current slider value"""
        slider_name = slider.name
        value = await self.page.evaluate(f"""
            () => {{
                const sliders = document.querySelectorAll('input[type="range"]');
                for (let s of sliders) {{
                    if (s.getAttribute('aria-label') === '{slider_name}' ||
                        s.closest('.sliderParameter')?.querySelector('h4')?.textContent?.includes('{slider_name}')) {{
                        return parseFloat(s.value);
                    }}
                }}
                return null;
            }}
        """)
        return float(value) if value else 0.0


import asyncio
