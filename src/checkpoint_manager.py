"""
Checkpoint manager for resume/recovery functionality
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

from config import CHECKPOINTS_DIR

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages checkpoints for recovery"""
    
    def __init__(self, checkpoint_dir: Path = CHECKPOINTS_DIR):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_file = checkpoint_dir / "checkpoint.json"
        self.progress_file = checkpoint_dir / "progress.json"
    
    def save_checkpoint(self, state: Dict[str, Any]):
        """Save current state to checkpoint"""
        state['last_saved'] = datetime.now().isoformat()
        
        try:
            with open(self.checkpoint_file, 'w') as f:
                json.dump(state, f, indent=2)
            logger.debug(f"Checkpoint saved: {state.get('current_index', 'unknown')}")
        except Exception as e:
            logger.error(f"Error saving checkpoint: {e}")
    
    def load_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Load latest checkpoint"""
        if not self.checkpoint_file.exists():
            return None
        
        try:
            with open(self.checkpoint_file, 'r') as f:
                state = json.load(f)
            logger.info(f"Loaded checkpoint from {state.get('last_saved', 'unknown')}")
            return state
        except Exception as e:
            logger.error(f"Error loading checkpoint: {e}")
            return None
    
    def clear_checkpoint(self):
        """Clear checkpoint file"""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
            logger.info("Checkpoint cleared")
    
    def save_progress(self, progress: Dict[str, Any]):
        """Save progress information"""
        try:
            with open(self.progress_file, 'w') as f:
                json.dump(progress, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving progress: {e}")
    
    def load_progress(self) -> Dict[str, Any]:
        """Load progress information"""
        if not self.progress_file.exists():
            return {}
        
        try:
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading progress: {e}")
            return {}
    
    def get_completed_hashes(self) -> List[str]:
        """Get list of completed combination hashes"""
        checkpoint = self.load_checkpoint()
        if checkpoint:
            return checkpoint.get('completed_hashes', [])
        return []
