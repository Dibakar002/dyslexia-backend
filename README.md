# Dyslexia Detection Backend

AI-powered dyslexia detection system using handwriting analysis with CRNN models and local background removal.

## Features

- 🤖 **Local Background Removal**: Uses U2-Net model via rembg library (no external API required)
- 📝 **Handwriting Analysis**: CRNN-based dyslexia detection from handwriting samples
- 🚀 **FastAPI Backend**: High-performance REST API
- 🔒 **Secure Configuration**: Environment-based secrets management
- 📊 **GPU Support**: Optional CUDA acceleration for faster inference

## Project Structure

```
dyslexia-backend/
├── src/
│   └── dyslexia_backend/
│       ├── __init__.py           # Package initialization
│       ├── main.py               # FastAPI application and endpoints
│       ├── config.py             # Configuration management
│       ├── models.py             # CRNN neural network models
│       ├── background_remover.py # Background removal module
│       └── models/
│           ├── crnn_pretrained_iam.pth                      # Pre-trained CRNN model
│           └── dyslexia_classifier_unfrozen_best_with_corrected.pth  # Dyslexia classifier
├── tests/                      # Unit tests
├── docs/                       # Documentation
│   ├── design.md
│   ├── requirements.md
│   └── tasks.md
├── .env                        # Environment variables (not in git)
├── .env.example                # Example environment configuration
├── .gitignore                  # Git ignore rules
├── pyproject.toml              # Modern Python packaging
├── requirements.txt            # Python dependencies (legacy)
├── run.py                      # Application entry point
├── Dockerfile                  # Docker configuration
└── README.md                   # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-capable GPU for faster inference

### Setup Steps

1. **Clone the repository**
   ```bash
   cd dyslexia-backend
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Copy the example .env file
   cp .env.example .env
   
   # Edit .env and configure your settings
   # Note: The .env file is git-ignored for security
   ```

5. **Download model files**
   
   Place the following model files in the `src/dyslexia_backend/models/` directory:
   - `crnn_pretrained_iam.pth` - Pre-trained CRNN model
   - `dyslexia_classifier_unfrozen_best_with_corrected.pth` - Dyslexia classifier
   
   The U2-Net background removal model (~176MB) will be automatically downloaded on first use.

## Configuration

All configuration is managed through environment variables in the `.env` file:

### Application Settings
- `ENVIRONMENT`: Environment mode (development/production)
- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 8000)

### Model Paths
- `CRNN_PRETRAINED_PATH`: Path to CRNN model file
- `DYSLEXIA_CLASSIFIER_PATH`: Path to classifier model file

### Background Removal Settings
- `BG_REMOVAL_MODEL`: Model variant (u2net/u2netp)
- `BG_REMOVAL_DEVICE`: Device for inference (cpu/cuda)
- `BG_REMOVAL_MAX_DIM`: Maximum image dimension (default: 4096)
- `BG_REMOVAL_LOG_LEVEL`: Logging level (DEBUG/INFO/WARNING/ERROR)

### Logging
- `LOG_LEVEL`: Application log level (default: INFO)

## Running the Application

### Development Mode

```bash
python run.py
```

The API will be available at `http://localhost:8000`

### Production Mode

```bash
# Set environment to production in .env
ENVIRONMENT=production

# Run with uvicorn directly
uvicorn dyslexia_backend.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Using Docker

```bash
# Build the image
docker build -t dyslexia-backend .

# Run the container
docker run -p 8000:8000 --env-file .env dyslexia-backend
```

## API Endpoints

### Root Endpoint
```
GET /
```
Returns API information and available endpoints.

### Health Check
```
GET /health
```
Returns system health status and model information.

### Predict Dyslexia
```
POST /predict/
```
Upload a handwriting image and receive dyslexia prediction.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: Image file (PNG, JPEG, JPG, BMP)

**Response:**
```json
{
  "prediction": 0,
  "label": "Non-Dyslexic",
  "confidence": 0.8542
}
```

## API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov-report=html

# Run specific test file
pytest tests/test_background_remover.py
```

## Development

### Code Structure

- **app/main.py**: FastAPI application, endpoints, and request handling
- **app/models.py**: Neural network model definitions (CRNN, Classifier)
- **app/background_remover.py**: Background removal logic using rembg
- **app/config.py**: Configuration management and environment variables

### Adding New Features

1. Create feature branch
2. Implement changes in appropriate module
3. Add tests
4. Update documentation
5. Submit pull request

## Troubleshooting

### Model Download Issues

If the U2-Net model fails to download automatically:
```bash
# Manually download the model
python -c "from rembg import new_session; new_session('u2net')"
```

### CUDA Not Available

If you see "CUDA requested but not available":
- Verify CUDA installation: `nvidia-smi`
- Check PyTorch CUDA support: `python -c "import torch; print(torch.cuda.is_available())"`
- Set `BG_REMOVAL_DEVICE=cpu` in .env to use CPU instead

### Memory Issues

For large images or limited memory:
- Reduce `BG_REMOVAL_MAX_DIM` in .env
- Use lightweight model: `BG_REMOVAL_MODEL=u2netp`
- Reduce `BG_REMOVAL_MAX_MEMORY` setting

## Performance

### Background Removal
- CPU: ~3-5 seconds per image (1024x1024)
- GPU: ~0.5-1 second per image (1024x1024)

### Dyslexia Classification
- ~0.1-0.2 seconds per image (after preprocessing)

## Security

- ✅ API keys and secrets stored in .env (git-ignored)
- ✅ Error messages sanitized to prevent information leakage
- ✅ Input validation for uploaded files
- ✅ Dimension limits to prevent resource exhaustion

## License

[Your License Here]

## Support

For issues and questions:
- Create an issue on GitHub
- Contact: [Your Contact Info]

## Acknowledgments

- rembg library for background removal
- U2-Net model for salient object detection
- FastAPI framework
- PyTorch deep learning framework
