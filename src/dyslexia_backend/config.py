"""
Configuration module for the dyslexia detection backend.

This module provides centralized configuration management using environment
variables loaded from .env file.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# =========================
# LOGGING CONFIGURATION
# =========================

def setup_logging():
    """
    Configure logging for the application.
    
    Sets up a logger with appropriate formatting and level based on
    environment variables.
    """
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    return logging.getLogger("dyslexia_backend")


# Initialize logger
logger = setup_logging()


# =========================
# APPLICATION CONFIGURATION
# =========================

class AppConfig:
    """Main application configuration."""
    
    # Environment
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
    
    # Server configuration
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))
    
    # Model paths
    CRNN_PRETRAINED_PATH = os.getenv("CRNN_PRETRAINED_PATH", str(Path(__file__).parent / "models" / "crnn_pretrained_iam.pth"))
    DYSLEXIA_CLASSIFIER_PATH = os.getenv("DYSLEXIA_CLASSIFIER_PATH", str(Path(__file__).parent / "models" / "dyslexia_classifier_unfrozen_best_with_corrected.pth"))
    
    # API Keys
    REMOVE_BG_API_KEY = os.getenv("REMOVE_BG_API_KEY")
    
    @classmethod
    def log_config(cls):
        """Log current configuration settings for debugging."""
        logger.info("Application Configuration:")
        logger.info(f"  Environment: {cls.ENVIRONMENT}")
        logger.info(f"  Host: {cls.HOST}")
        logger.info(f"  Port: {cls.PORT}")
        logger.info(f"  CRNN Model Path: {cls.CRNN_PRETRAINED_PATH}")
        logger.info(f"  Classifier Path: {cls.DYSLEXIA_CLASSIFIER_PATH}")


# =========================
# BACKGROUND REMOVAL CONFIGURATION
# =========================

class BackgroundRemovalConfig:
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
    
    # Logging
    LOG_LEVEL = os.getenv("BG_REMOVAL_LOG_LEVEL", "INFO").upper()
    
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
        
        logger.info("Background removal configuration validated successfully")
    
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
BackgroundRemovalConfig.validate()
