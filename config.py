"""
Configuration module for background removal.

This module provides centralized configuration management for the local
background removal system, including model settings, device selection,
and performance tuning parameters.
"""

import os
import logging
from pathlib import Path


# =========================
# LOGGING CONFIGURATION
# =========================

def setup_logging():
    """
    Configure logging for background removal operations.
    
    Sets up a logger with appropriate formatting and level based on
    environment variables.
    """
    log_level = os.getenv("BG_REMOVAL_LOG_LEVEL", "INFO").upper()
    
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger = logging.getLogger("background_removal")
    logger.setLevel(getattr(logging, log_level, logging.INFO))
    
    return logger


# Initialize logger
logger = setup_logging()


# =========================
# CONFIGURATION CLASS
# =========================

class Config:
    """Configuration for background removal system."""
    
    # Model configuration
    MODEL_NAME = os.getenv("BG_REMOVAL_MODEL", "u2net")  # or "u2netp" for lightweight
    MODEL_PATH = os.getenv("BG_REMOVAL_MODEL_PATH", str(Path.home() / ".u2net"))
    
    # Device configuration
    DEVICE = os.getenv("BG_REMOVAL_DEVICE", "cpu")  # or "cuda" for GPU
    
    # Performance configuration
    MAX_IMAGE_DIMENSION = int(os.getenv("BG_REMOVAL_MAX_DIM", "4096"))
    ALPHA_MATTING = os.getenv("BG_REMOVAL_ALPHA_MATTING", "false").lower() == "true"
    
    # Resource limits
    MAX_MEMORY_MB = int(os.getenv("BG_REMOVAL_MAX_MEMORY", "2048"))
    
    @classmethod
    def validate(cls):
        """
        Validate configuration settings.
        
        Raises:
            ValueError: If configuration values are invalid
        """
        if cls.MODEL_NAME not in ["u2net", "u2netp"]:
            raise ValueError(f"Invalid model name: {cls.MODEL_NAME}. Must be 'u2net' or 'u2netp'")
        
        if cls.DEVICE not in ["cpu", "cuda"]:
            raise ValueError(f"Invalid device: {cls.DEVICE}. Must be 'cpu' or 'cuda'")
        
        if cls.MAX_IMAGE_DIMENSION <= 0:
            raise ValueError(f"Invalid MAX_IMAGE_DIMENSION: {cls.MAX_IMAGE_DIMENSION}. Must be positive")
        
        if cls.MAX_MEMORY_MB <= 0:
            raise ValueError(f"Invalid MAX_MEMORY_MB: {cls.MAX_MEMORY_MB}. Must be positive")
        
        logger.info("Configuration validated successfully")
    
    @classmethod
    def log_config(cls):
        """Log current configuration settings for debugging."""
        logger.info("Background Removal Configuration:")
        logger.info(f"  Model Name: {cls.MODEL_NAME}")
        logger.info(f"  Model Path: {cls.MODEL_PATH}")
        logger.info(f"  Device: {cls.DEVICE}")
        logger.info(f"  Max Image Dimension: {cls.MAX_IMAGE_DIMENSION}")
        logger.info(f"  Alpha Matting: {cls.ALPHA_MATTING}")
        logger.info(f"  Max Memory (MB): {cls.MAX_MEMORY_MB}")


# Validate configuration on module import
Config.validate()
