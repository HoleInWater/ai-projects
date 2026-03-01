#!/bin/bash
cd /home/landonadams/snowrider-ai
source venv/bin/activate
exec python3 -m uvicorn backend.server:app --host 0.0.0.0 --port 3000 --reload
