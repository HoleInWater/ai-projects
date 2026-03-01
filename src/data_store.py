"""
Data storage module - handles CSV, JSON, and SQLite output
"""
import csv
import json
import sqlite3
import logging
import os
from typing import Dict, Any, List
from pathlib import Path
from datetime import datetime
import asyncio
import aiofiles

from config import DATA_DIR

logger = logging.getLogger(__name__)


class DataStore:
    """Handles all data persistence"""
    
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self.csv_path = data_dir / "results.csv"
        self.json_path = data_dir / "results.json"
        self.db_path = data_dir / "results.db"
        
        self._init_csv()
        self._init_db()
        
        # In-memory buffer for JSON
        self.json_results: List[Dict] = []
        self._load_existing_json()
    
    def _init_csv(self):
        """Initialize CSV file with headers"""
        if not self.csv_path.exists():
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'id', 'timestamp', 'combination_hash',
                    'reproduction', 'migration', 'death',
                    'predators', 'food',
                    'summer_fishing', 'fall_fishing', 'winter_fishing', 'spring_fishing',
                    'final_population', 'stage', 'error'
                ])
    
    def _init_db(self):
        """Initialize SQLite database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS simulations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                combination_hash TEXT UNIQUE,
                slider_values TEXT,
                final_population REAL,
                stage INTEGER,
                graph_data TEXT,
                error TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_hash ON simulations(combination_hash)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_stage ON simulations(stage)
        """)
        
        conn.commit()
        conn.close()
    
    def _load_existing_json(self):
        """Load existing JSON results for resuming"""
        if self.json_path.exists():
            try:
                with open(self.json_path, 'r') as f:
                    self.json_results = json.load(f)
                logger.info(f"Loaded {len(self.json_results)} existing results")
            except json.JSONDecodeError:
                self.json_results = []
    
    async def save_result(self, combination: Dict[str, float], result: Dict[str, Any]):
        """Save a single simulation result"""
        combination_hash = self._hash_combination(combination)
        
        # Check if already exists
        if await self._exists_in_csv(combination_hash):
            logger.debug(f"Skipping duplicate: {combination_hash}")
            return False
        
        # Extract values
        reproduction = combination.get('Reproduction', '')
        migration = combination.get('Migration', '')
        death = combination.get('Death', '')
        predators = combination.get('Predators', '')
        food = combination.get('Food', '')
        summer_fishing = combination.get('Summer Fishing', '')
        fall_fishing = combination.get('Fall Fishing', '')
        winter_fishing = combination.get('Winter Fishing', '')
        spring_fishing = combination.get('Spring Fishing', '')
        
        final_pop = result.get('final_population')
        stage = result.get('stage_info', {}).get('stage')
        error = result.get('error', '')
        
        timestamp = datetime.now().isoformat()
        
        # Save to CSV
        await self._save_csv([
            timestamp, combination_hash,
            reproduction, migration, death,
            predators, food,
            summer_fishing, fall_fishing, winter_fishing, spring_fishing,
            final_pop, stage, error
        ])
        
        # Save to JSON
        json_entry = {
            "timestamp": timestamp,
            "combination_hash": combination_hash,
            "slider_values": combination,
            "final_population": final_pop,
            "stage": stage,
            "graph_data": result.get('graph_data'),
            "error": error
        }
        self.json_results.append(json_entry)
        await self._save_json()
        
        # Save to SQLite
        self._save_sqlite(json_entry)
        
        return True
    
    async def combination_exists(self, combination_hash: str) -> bool:
        """Check if combination already exists (async)"""
        # Check SQLite first (faster)
        if self._exists_in_sqlite(combination_hash):
            return True
        # Also check CSV
        return await self._exists_in_csv(combination_hash)
    
    async def _exists_in_csv(self, combination_hash: str) -> bool:
        """Check if combination already exists in CSV"""
        try:
            with open(self.csv_path, 'r') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                for row in reader:
                    if len(row) > 2 and row[2] == combination_hash:
                        return True
        except Exception as e:
            logger.warning(f"Error checking CSV: {e}")
        return False
    
    async def _save_csv(self, row: List):
        """Append row to CSV (sync for simplicity)"""
        try:
            with open(self.csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)
                f.flush()
            logger.info(f"CSV saved: {row[:3]}...")
        except Exception as e:
            logger.error(f"Error saving CSV: {e}")
    
    async def _save_json(self):
        """Save JSON results (sync for simplicity)"""
        try:
            with open(self.json_path, 'w') as f:
                json.dump(self.json_results, f, indent=2)
                f.flush()
            logger.info(f"JSON saved: {len(self.json_results)} results")
        except Exception as e:
            logger.error(f"Error saving JSON: {e}")
    
    def _save_sqlite(self, entry: Dict):
        """Save to SQLite"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT OR IGNORE INTO simulations 
                (timestamp, combination_hash, slider_values, final_population, stage, graph_data, error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                entry['timestamp'],
                entry['combination_hash'],
                json.dumps(entry['slider_values']),
                entry['final_population'],
                entry['stage'],
                json.dumps(entry.get('graph_data')),
                entry['error']
            ))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Error saving SQLite: {e}")
    
    def _exists_in_sqlite(self, combination_hash: str) -> bool:
        """Check if combination exists in SQLite"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM simulations WHERE combination_hash = ? LIMIT 1", (combination_hash,))
            exists = cursor.fetchone() is not None
            conn.close()
            return exists
        except Exception as e:
            logger.warning(f"Error checking SQLite: {e}")
            return False
    
    @staticmethod
    def _hash_combination(combination: Dict[str, float]) -> str:
        """Generate hash for combination"""
        import hashlib
        serialized = json.dumps(combination, sort_keys=True)
        return hashlib.md5(serialized.encode()).hexdigest()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about saved results"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM simulations")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM simulations WHERE error IS NULL OR error = ''")
        successful = cursor.fetchone()[0]
        
        cursor.execute("SELECT AVG(final_population) FROM simulations WHERE final_population IS NOT NULL")
        avg_pop = cursor.fetchone()[0]
        
        cursor.execute("SELECT MAX(final_population) FROM simulations WHERE final_population IS NOT NULL")
        max_pop = cursor.fetchone()[0]
        
        cursor.execute("SELECT MIN(final_population) FROM simulations WHERE final_population IS NOT NULL")
        min_pop = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "total_simulations": total,
            "successful": successful,
            "failed": total - successful,
            "avg_population": avg_pop,
            "max_population": max_pop,
            "min_population": min_pop
        }
