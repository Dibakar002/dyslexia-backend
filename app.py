import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from PIL import Image, ImageEnhance
import torchvision.transforms as transforms
import io
import numpy as np

from rembg import remove, new_session

app = FastAPI()

device = torch.device("cpu")

# =========================
# INIT REMBG SESSION
# =========================
session = new_session("u2net")


# =========================
# CRNN MODEL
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
# 🔥 IMPROVED PREPROCESSING
# =========================

def preprocess_with_rembg(image_bytes):
    # Step 1: Background removal
    output = remove(image_bytes, session=session)

    # Step 2: Load RGBA
    img = Image.open(io.BytesIO(output)).convert("RGBA")

    # Step 3: Add black background
    black_bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
    img = Image.alpha_composite(black_bg, img)

    # Step 4: Convert to grayscale
    img = img.convert("L")

    # 🔥 Step 5: Increase contrast (VERY IMPORTANT)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(2.0)

    # 🔥 Step 6: Threshold to remove noise
    img_np = np.array(img)
    img_np = (img_np > 150) * 255  # tweak 130–170 if needed

    img = Image.fromarray(img_np.astype("uint8"))

    return img


# =========================
# API ENDPOINT
# =========================

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()

        # Preprocess
        image = preprocess_with_rembg(contents)

        # Transform
        image = transform(image).unsqueeze(0)

        # Prediction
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
        return {
            "error": str(e)
        }