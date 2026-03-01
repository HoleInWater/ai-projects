#!/usr/bin/env python3
import sys
import os

os.chdir('/home/landonadams/snowrider-ai')
sys.path.insert(0, '/home/landonadams/snowrider-ai')

from backend.server import app
import uvicorn

if __name__ == "__main__":
    print("Starting Snow Rider AI Server on http://localhost:3000")
    uvicorn.run(app, host="0.0.0.0", port=3000)
