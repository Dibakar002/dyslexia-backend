"""
Main FastAPI application for dyslexia detection.

This module contains the FastAPI application with endpoints for
handwriting analysis and dyslexia prediction.
"""

import torch
import io
import numpy as np
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torchvision.transforms as transforms

from .config import AppConfig, BackgroundRemovalConfig, logger
from .background_remover import BackgroundRemover, BackgroundRemovalError
from .models import CRNN, CRNNClassifierUnfrozen


# =========================
# INITIALIZE FASTAPI APP
# =========================

app = FastAPI(
    title="Dyslexia Detection API",
    description="API for detecting dyslexia from handwriting samples using CRNN models",
    version="1.0.0"
)


# =========================
# GLOBAL VARIABLES
# =========================

# Background remover instance (initialized at startup)
bg_remover = None

# Device for model inference
device = torch.device("cpu")

# Models (loaded at startup)
model = None

# Image transformation pipeline
transform = transforms.Compose([
    transforms.Resize((64, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# =========================
# STARTUP EVENT
# =========================

@app.on_event("startup")
async def startup_event():
    """
    Initialize models and background remover on application startup.
    
    This function is called when the FastAPI application starts up.
    It loads the CRNN models and initializes the BackgroundRemover.
    
    Raises:
        Exception: If initialization fails
    """
    global bg_remover, model
    
    try:
        # Log application configuration
        logger.info("=" * 60)
        logger.info("Starting Dyslexia Detection Backend")
        logger.info("=" * 60)
        AppConfig.log_config()
        
        # Initialize BackgroundRemover
        logger.info("\n" + "=" * 60)
        logger.info("Initializing Background Remover")
        logger.info("=" * 60)
        BackgroundRemovalConfig.log_config()
        
        bg_remover = BackgroundRemover(
            model_name=BackgroundRemovalConfig.MODEL_NAME,
            device=BackgroundRemovalConfig.DEVICE
        )
        
        model_info = bg_remover.get_model_info()
        logger.info(
            f"Background remover initialized: "
            f"model={model_info['model_name']}, "
            f"device={model_info['device']}, "
            f"status={model_info['status']}"
        )
        
        # Load CRNN models
        logger.info("\n" + "=" * 60)
        logger.info("Loading CRNN Models")
        logger.info("=" * 60)
        
        vocabulary_size = 83
        
        # Load base CRNN
        logger.info(f"Loading base CRNN from {AppConfig.CRNN_PRETRAINED_PATH}")
        base_crnn = CRNN(num_classes=vocabulary_size + 1).to(device)
        base_crnn.load_state_dict(
            torch.load(AppConfig.CRNN_PRETRAINED_PATH, map_location=device)
        )
        base_crnn.eval()
        logger.info("Base CRNN loaded successfully")
        
        # Load dyslexia classifier
        logger.info(f"Loading dyslexia classifier from {AppConfig.DYSLEXIA_CLASSIFIER_PATH}")
        model = CRNNClassifierUnfrozen(base_crnn, num_classes=1).to(device)
        model.load_state_dict(
            torch.load(AppConfig.DYSLEXIA_CLASSIFIER_PATH, map_location=device)
        )
        model.eval()
        logger.info("Dyslexia classifier loaded successfully")
        
        logger.info("\n" + "=" * 60)
        logger.info("Application startup completed successfully")
        logger.info("=" * 60 + "\n")
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        logger.error("Application startup aborted")
        raise


# =========================
# API ENDPOINTS
# =========================

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Dyslexia Detection API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "predict": "/predict/",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "background_remover": bg_remover.get_model_info() if bg_remover else "not_initialized",
        "classifier": "loaded" if model is not None else "not_loaded"
    }


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Predict dyslexia from handwriting sample.
    
    This endpoint accepts an image file containing handwriting and returns
    a prediction indicating whether the handwriting shows signs of dyslexia.
    
    Args:
        file: Uploaded image file (PNG, JPEG, JPG, BMP)
        
    Returns:
        JSON response with prediction, label, and confidence score
    """
    try:
        # Read uploaded file
        contents = await file.read()
        logger.info(f"Processing uploaded file: {file.filename}")

        # STEP 1: Remove background using local AI model
        try:
            bg_removed = bg_remover.remove_background(contents)
            logger.debug("Background removed successfully")
        except BackgroundRemovalError as e:
            logger.error(f"Background removal failed: {e}")
            return {"error": f"Background removal failed: {str(e)}"}

        # STEP 2: Load as RGBA
        image = Image.open(io.BytesIO(bg_removed)).convert("RGBA")

        # STEP 3: Composite with black background
        black_bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
        image = Image.alpha_composite(black_bg, image)

        # STEP 4: Convert to grayscale
        image = image.convert("L")

        # STEP 5: Apply binary threshold
        img_np = np.array(image)
        img_np = (img_np > 128) * 255
        image = Image.fromarray(img_np.astype("uint8"))

        # STEP 6: Apply transformations
        image_tensor = transform(image).unsqueeze(0)

        # STEP 7: Run prediction
        with torch.no_grad():
            output = model(image_tensor)
            prob = torch.sigmoid(output)
            prob_value = prob.item()
            prediction = int(prob_value > 0.5)
            confidence = prob_value if prediction == 1 else 1 - prob_value

        label = "Dyslexic" if prediction == 1 else "Non-Dyslexic"
        
        logger.info(f"Prediction: {label} (confidence: {confidence:.4f})")

        return {
            "prediction": prediction,
            "label": label,
            "confidence": float(confidence)
        }

    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return {"error": str(e)}
