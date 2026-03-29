"""
Application entry point.

This script starts the FastAPI application using uvicorn.
"""

import sys
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

import uvicorn
from dyslexia_backend.config import AppConfig

if __name__ == "__main__":
    uvicorn.run(
        "dyslexia_backend.main:app",
        host=AppConfig.HOST,
        port=AppConfig.PORT,
        reload=AppConfig.ENVIRONMENT == "development"
    )
