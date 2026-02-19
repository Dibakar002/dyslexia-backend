import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torchvision.transforms as transforms
import io

app = FastAPI()

device = torch.device("cpu")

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
# CRNN CLASSIFIER UNFROZEN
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
# LOAD MODEL WEIGHTS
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
# IMAGE TRANSFORM
# =========================

transform = transforms.Compose([
    transforms.Resize((64, 256)),
    transforms.Grayscale(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# =========================
# PREDICTION ENDPOINT
# =========================

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        prob = torch.sigmoid(output)
        prob_value = prob.item()
        prediction = int(prob_value > 0.5)

        if prediction == 1:
            confidence = prob_value
        else:
            confidence = 1 - prob_value

    label = "Dyslexic" if prediction == 1 else "Non-Dyslexic"

    return {
        "prediction": prediction,
        "label": label,
        "confidence": float(confidence)
    }


