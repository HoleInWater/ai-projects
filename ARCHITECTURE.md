# Fishery Simulation Automation

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CONTROLLER                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│  │  Scheduler   │  │  Checkpoint   │  │   Logger     │             │
│  │              │  │   Manager     │  │              │             │
│  └──────────────┘  └──────────────┘  └──────────────┘             │
└─────────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│   Browser     │    │   Slider      │    │    Result     │
│   Manager     │    │   Detector    │    │    Scraper    │
│  (Playwright) │    │               │    │               │
└───────────────┘    └───────────────┘    └───────────────┘
                              │
                              ▼
                    ┌───────────────┐
                    │   Combination │
                    │   Generator   │
                    └───────────────┘
                              │
                              ▼
                    ┌───────────────┐
                    │    Data       │
                    │    Store      │
                    │(CSV/JSON/SQL) │
                    └───────────────┘
```

## Components

1. **Controller** - Main orchestration, progress tracking, error handling
2. **BrowserManager** - Playwright browser lifecycle, page management
3. **SliderDetector** - Dynamically finds all sliders, extracts min/max/step
4. **CombinationGenerator** - Generates valid combinations with batching
5. **ResultScraper** - Extracts graph data, final values, outcomes
6. **DataStore** - CSV, JSON, SQLite persistence
7. **CheckpointManager** - Recovery from interruptions, resume capability
8. **Logger** - Structured logging with rotation

## Data Flow

1. Start browser → Navigate to URL
2. Detect sliders dynamically (by data-step stage)
3. Generate combinations in batches
4. For each combination:
   - Set slider values
   - Trigger simulation run
   - Wait for completion
   - Scrape results
   - Save to data store
   - Update checkpoint
5. Handle errors with retry logic

## Performance Optimizations

- Parallel browser instances for batch processing
- Incremental checkpoint saves
- Memory-efficient streaming for large datasets
- Rate limiting to prevent browser crashes
- Combination pruning for similar results
