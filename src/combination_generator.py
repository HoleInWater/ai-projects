"""
Combination generator with intelligent batching
"""
import itertools
import logging
from typing import List, Dict, Any, Iterator, Tuple
import hashlib
import json

from slider_detector import SliderInfo
from config import STEP_MULTIPLIERS

logger = logging.getLogger(__name__)


class CombinationGenerator:
    """Generates slider value combinations"""
    
    def __init__(self, sliders: List[SliderInfo]):
        self.sliders = sliders
        self._precompute_values()
    
    def _precompute_values(self):
        """Precompute possible values for each slider"""
        for slider in self.sliders:
            # Apply step multiplier to reduce combinations
            multiplier = 1
            step_str = str(slider.step)
            if step_str in STEP_MULTIPLIERS:
                multiplier = STEP_MULTIPLIERS[step_str]
            
            slider.values = slider.get_values(multiplier)
            logger.info(f"Slider '{slider.name}': {len(slider.values)} values (multiplier={multiplier})")
    
    def get_total_combinations(self) -> int:
        """Get total number of combinations"""
        total = 1
        for slider in self.sliders:
            total *= len(slider.values)
        return total
    
    def generate_all(self) -> Iterator[Dict[str, float]]:
        """Generate all combinations as iterator"""
        if not self.sliders:
            return
        
        # Create list of value lists
        value_lists = [slider.values for slider in self.sliders]
        
        # Generate combinations
        for combination in itertools.product(*value_lists):
            result = {}
            for i, slider in enumerate(self.sliders):
                result[slider.name] = combination[i]
            yield result
    
    def generate_batches(self, batch_size: int = 50) -> Iterator[List[Dict[str, float]]]:
        """Generate combinations in batches"""
        batch = []
        for combination in self.generate_all():
            batch.append(combination)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        
        if batch:
            yield batch
    
    @staticmethod
    def combination_hash(combination: Dict[str, float]) -> str:
        """Generate unique hash for combination"""
        serialized = json.dumps(combination, sort_keys=True)
        return hashlib.md5(serialized.encode()).hexdigest()
    
    @staticmethod
    def combination_to_filename(combination: Dict[str, float]) -> str:
        """Convert combination to filename-safe string"""
        parts = [f"{k.replace(' ', '_')}_{v}" for k, v in sorted(combination.items())]
        return "__".join(parts)
