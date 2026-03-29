import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torchvision.transforms as transforms
import io
import requests
import os
import numpy as np

from background_remover import BackgroundRemover
from config import Config, logger

app = FastAPI()

# Global background remover instance (initialized at startup)
bg_remover = None


@app.on_event("startup")
async def startup_event():
    """
    Initialize background remover on application startup.
    
    This function is called when the FastAPI application starts up.
    It initializes the BackgroundRemover with configuration from the
    Config class and logs successful initialization.
    
    If initialization fails, the error is logged and re-raised to
    prevent the application from starting with a broken background
    removal system.
    
    Raises:
        Exception: If BackgroundRemover initialization fails
    """
    global bg_remover
    
    try:
        # Log configuration settings for debugging
        Config.log_config()
        
        # Initialize BackgroundRemover with configuration
        logger.info("Initializing BackgroundRemover...")
        bg_remover = BackgroundRemover(
            model_name=Config.MODEL_NAME,
            device=Config.DEVICE
        )
        
        # Log successful initialization with model info
        model_info = bg_remover.get_model_info()
        logger.info(
            f"Background remover initialized successfully: "
            f"model={model_info['model_name']}, "
            f"device={model_info['device']}, "
            f"status={model_info['status']}"
        )
        
    except Exception as e:
        # Log the error with full details
        logger.error(f"Failed to initialize background remover: {e}")
        logger.error("Application startup aborted due to initialization failure")
        # Re-raise to prevent startup
        raise


device = torch.device("cpu")

# =========================
# REMOVE.BG API SETUP
# =========================

REMOVE_BG_API_KEY = os.getenv("REMOVE_BG_API_KEY")

def remove_background(image_bytes):
    response = requests.post(
        "https://api.remove.bg/v1.0/removebg",
        files={"image_file": ("image.png", image_bytes)},
        data={"size": "auto"},
        headers={"X-Api-Key": REMOVE_BG_API_KEY},
    )

    if response.status_code != 200:
        raise Exception(f"Remove.bg failed: {response.text}")

    return response.content


# =========================
# CRNN MODEL (FROM NOTEBOOK)
# =========================

class CRNN(nn.Module):
    def __init__(self, num_classes, rnn_hidden_size=256):
        super(CRNN, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2,2), stride=(2,1), padding=(0,1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(True), nn.BatchNorm2d(512),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.BatchNorm2d(512),
            nn.MaxPool2d(kernel_size=(2,2), stride=(2,1), padding=(0,1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(True)
        )

        self.map_to_sequence = nn.Linear(512 * 3, rnn_hidden_size)
        self.gru1 = nn.GRU(rnn_hidden_size, rnn_hidden_size, bidirectional=True)
        self.gru2 = nn.GRU(rnn_hidden_size * 2, rnn_hidden_size, bidirectional=True)
        self.output = nn.Linear(rnn_hidden_size * 2, num_classes)

    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.view(b, c * h, w).permute(2, 0, 1)
        seq = self.map_to_sequence(conv)
        out1, _ = self.gru1(seq)
        out2, _ = self.gru2(out1)
        return self.output(out2)


# =========================
# CRNN CLASSIFIER
# =========================

class CRNNClassifierUnfrozen(nn.Module):
    def __init__(self, original_crnn, num_classes=1, rnn_hidden_size=256):
        super().__init__()
        self.cnn = original_crnn.cnn
        self.map_to_sequence = original_crnn.map_to_sequence
        self.gru1 = original_crnn.gru1
        self.gru2 = original_crnn.gru2

        self.classification_head = nn.Sequential(
            nn.Linear(rnn_hidden_size * 2, rnn_hidden_size),
            nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(rnn_hidden_size, num_classes)
        )

    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.view(b, c * h, w).permute(2, 0, 1)
        seq = self.map_to_sequence(conv)
        out1, _ = self.gru1(seq)
        out2, _ = self.gru2(out1)
        features = torch.mean(out2, dim=0)
        return self.classification_head(features)


# =========================
# LOAD MODEL
# =========================

vocabulary_size = 83

base_crnn = CRNN(num_classes=vocabulary_size + 1).to(device)
base_crnn.load_state_dict(
    torch.load("crnn_pretrained_iam.pth", map_location=device)
)
base_crnn.eval()

model = CRNNClassifierUnfrozen(base_crnn, num_classes=1).to(device)
model.load_state_dict(
    torch.load("dyslexia_classifier_unfrozen_best_with_corrected.pth", map_location=device)
)
model.eval()

print("Model loaded successfully")


# =========================
# TRANSFORM
# =========================

transform = transforms.Compose([
    transforms.Resize((64, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# =========================
# PREDICT API
# =========================

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()

        # STEP 1: Remove background
        bg_removed = remove_background(contents)

        # STEP 2: Load as RGBA
        image = Image.open(io.BytesIO(bg_removed)).convert("RGBA")

        # STEP 3: Black background
        black_bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
        image = Image.alpha_composite(black_bg, image)

        # STEP 4: Grayscale
        image = image.convert("L")

        # STEP 5: Binary threshold (IMPORTANT)
        img_np = np.array(image)
        img_np = (img_np > 128) * 255
        image = Image.fromarray(img_np.astype("uint8"))

        # STEP 6: Transform
        image = transform(image).unsqueeze(0)

        # STEP 7: Prediction
        with torch.no_grad():
            output = model(image)
            prob = torch.sigmoid(output)
            prob_value = prob.item()
            prediction = int(prob_value > 0.5)

            confidence = prob_value if prediction == 1 else 1 - prob_value

        label = "Dyslexic" if prediction == 1 else "Non-Dyslexic"

        return {
            "prediction": prediction,
            "label": label,
            "confidence": float(confidence)
        }

    except Exception as e:
        return {"error": str(e)}