# Design Document: Local Background Removal

## Overview

This design specifies the implementation of a local AI-based background removal system to replace the external remove.bg API in the dyslexia detection backend. The solution uses the **rembg** library, which provides a pre-trained U2-Net model for salient object detection and background removal.

### Key Design Decisions

1. **Library Selection: rembg**
   - Mature, well-maintained library specifically designed for background removal
   - Uses U2-Net deep learning model (state-of-the-art for salient object detection)
   - Simple API that matches our use case perfectly
   - Supports both CPU and GPU acceleration
   - No external API dependencies
   - Active community and regular updates

2. **Model: U2-Net**
   - Pre-trained on DUTS dataset for salient object detection
   - Produces high-quality alpha mattes for transparent backgrounds
   - Model size: ~176MB (u2net model) or ~4.7MB (u2netp lightweight model)
   - Proven performance on document and handwriting images

3. **Integration Strategy**
   - Drop-in replacement for the existing `remove_background()` function
   - Maintains identical interface: accepts image bytes, returns image bytes
   - Preserves RGBA output format for compatibility with downstream pipeline
   - Lazy model loading on first request to optimize startup time

### Research Summary

Background removal solutions evaluated:
- **rembg**: Selected for production use. Provides excellent quality, simple API, and active maintenance
- **backgroundremover**: Similar to rembg but less actively maintained
- **Custom U2-Net implementation**: Rejected due to complexity and maintenance burden
- **Segment Anything Model (SAM)**: Overkill for this use case, larger model size, more complex integration

The rembg library has been successfully used in production environments for similar document processing tasks and provides the best balance of quality, performance, and ease of integration.

## Architecture

### Component Overview

```mermaid
graph TD
    A[FastAPI Endpoint] --> B[Image Upload Handler]
    B --> C[Background Remover Module]
    C --> D[rembg Library]
    D --> E[U2-Net Model]
    E --> F[Model Weights File]
    C --> G[Image Preprocessing]
    G --> H[CRNN Classification Pipeline]
```

### Module Structure

```
dyslexia-backend/
├── app.py                          # Main FastAPI application
├── background_remover.py           # New module for background removal
├── models/
│   └── u2net.onnx                 # U2-Net model weights (auto-downloaded)
├── requirements.txt                # Updated with rembg dependency
└── config.py                       # Configuration management (new)
```

### Separation of Concerns

1. **background_remover.py**: Encapsulates all background removal logic
   - Model initialization and management
   - Image processing interface
   - Error handling specific to background removal
   - Resource management (GPU/CPU selection)

2. **app.py**: Maintains API endpoint logic
   - Request handling
   - Response formatting
   - Integration with preprocessing pipeline

3. **config.py**: Centralizes configuration
   - Model path configuration
   - Device selection (CPU/GPU)
   - Performance tuning parameters

## Components and Interfaces

### BackgroundRemover Class

```python
class BackgroundRemover:
    """
    Handles local background removal using the rembg library.
    
    Attributes:
        model_name: Name of the U2-Net model variant to use
        device: Torch device for inference ('cuda' or 'cpu')
        session: rembg RemBG session (lazy-loaded)
    """
    
    def __init__(self, model_name: str = "u2net", device: str = "cpu"):
        """
        Initialize the background remover.
        
        Args:
            model_name: Model variant ('u2net' or 'u2netp' for lightweight)
            device: Device for inference ('cuda' or 'cpu')
        """
        
    def remove_background(self, image_bytes: bytes) -> bytes:
        """
        Remove background from an image.
        
        Args:
            image_bytes: Input image as bytes (PNG, JPEG, JPG, BMP)
            
        Returns:
            Image bytes in PNG format with transparent background (RGBA)
            
        Raises:
            ValueError: If image format is invalid or corrupted
            RuntimeError: If model inference fails
            MemoryError: If insufficient memory for processing
        """
        
    def _ensure_session(self):
        """
        Lazy-load the rembg session on first use.
        Downloads model weights if not present.
        """
        
    def get_model_info(self) -> dict:
        """
        Return information about the loaded model.
        
        Returns:
            Dictionary with model_name, device, and status
        """
```

### Configuration Module

```python
# config.py

import os
from pathlib import Path

class Config:
    """Configuration for background removal."""
    
    # Model configuration
    MODEL_NAME = os.getenv("BG_REMOVAL_MODEL", "u2net")  # or "u2netp"
    MODEL_PATH = os.getenv("BG_REMOVAL_MODEL_PATH", "~/.u2net")
    
    # Device configuration
    DEVICE = os.getenv("BG_REMOVAL_DEVICE", "cpu")  # or "cuda"
    
    # Performance configuration
    MAX_IMAGE_DIMENSION = int(os.getenv("BG_REMOVAL_MAX_DIM", "4096"))
    ALPHA_MATTING = os.getenv("BG_REMOVAL_ALPHA_MATTING", "false").lower() == "true"
    
    # Resource limits
    MAX_MEMORY_MB = int(os.getenv("BG_REMOVAL_MAX_MEMORY", "2048"))
    
    @classmethod
    def validate(cls):
        """Validate configuration settings."""
        if cls.MODEL_NAME not in ["u2net", "u2netp"]:
            raise ValueError(f"Invalid model name: {cls.MODEL_NAME}")
        if cls.DEVICE not in ["cpu", "cuda"]:
            raise ValueError(f"Invalid device: {cls.DEVICE}")
```

### Integration Interface

The `remove_background()` function in `app.py` will be replaced with:

```python
# Global instance (initialized at startup)
bg_remover = None

@app.on_event("startup")
async def startup_event():
    """Initialize background remover on application startup."""
    global bg_remover
    try:
        bg_remover = BackgroundRemover(
            model_name=Config.MODEL_NAME,
            device=Config.DEVICE
        )
        logger.info(f"Background remover initialized: {bg_remover.get_model_info()}")
    except Exception as e:
        logger.error(f"Failed to initialize background remover: {e}")
        raise

def remove_background(image_bytes: bytes) -> bytes:
    """
    Remove background from image using local AI model.
    
    Args:
        image_bytes: Input image as bytes
        
    Returns:
        PNG image bytes with transparent background
    """
    return bg_remover.remove_background(image_bytes)
```

## Data Models

### Image Data Flow

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant BgRemover
    participant rembg
    participant Pipeline
    
    Client->>API: POST /predict/ (image file)
    API->>API: Read file bytes
    API->>BgRemover: remove_background(bytes)
    BgRemover->>rembg: process(bytes)
    rembg->>rembg: U2-Net inference
    rembg-->>BgRemover: RGBA PNG bytes
    BgRemover-->>API: PNG bytes
    API->>API: Load as PIL Image
    API->>Pipeline: Preprocess (grayscale, threshold)
    Pipeline->>Pipeline: CRNN classification
    Pipeline-->>API: Prediction result
    API-->>Client: JSON response
```

### Image Format Specifications

**Input Image**:
- Formats: PNG, JPEG, JPG, BMP
- Color space: RGB or RGBA
- Dimensions: Up to 4096x4096 pixels
- Encoding: Binary bytes

**Output Image**:
- Format: PNG
- Color space: RGBA (4 channels)
- Alpha channel: 0 (transparent) for background, 255 (opaque) for foreground
- Dimensions: Same as input
- Encoding: Binary bytes

**Intermediate Processing**:
- rembg internally resizes to 320x320 for U2-Net inference
- Alpha matte is generated at 320x320
- Alpha matte is upscaled back to original dimensions
- Final composite is created with transparent background

### Error Response Model

```python
class BackgroundRemovalError:
    """Error information for background removal failures."""
    error_type: str  # "invalid_image", "model_error", "memory_error", "timeout"
    message: str     # User-friendly error message
    details: str     # Technical details (optional, for logging)
```


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property Reflection

After analyzing all acceptance criteria, I identified the following testable properties and performed redundancy elimination:

**Redundancies Identified:**
- Properties 1.2 (RGBA format output) and 4.3 (PIL compatibility) are related - if output is valid RGBA PNG, it will be PIL-compatible. However, they test different aspects: 1.2 tests format correctness, 4.3 tests integration compatibility. Both provide value.
- Properties 4.3 (PIL compatibility) and 4.4 (BytesIO compatibility) are closely related - both test that output can be loaded. These can be combined into a single round-trip property.
- Property 6.5 (error messages don't expose sensitive info) applies to all error cases (6.1, 6.3, 6.4), so it should be tested across all error scenarios rather than separately.

**Properties After Reflection:**
The following properties provide unique validation value and will be implemented:

### Property 1: Format Acceptance

*For any* valid image in PNG, JPEG, JPG, or BMP format, the Background_Remover should successfully process it without raising a format-related error.

**Validates: Requirements 1.1**

### Property 2: RGBA Output Format

*For any* input image, the Background_Remover output should be a valid PNG image in RGBA format with 4 channels.

**Validates: Requirements 1.2**

### Property 3: Output Round-Trip Compatibility

*For any* output from Background_Remover, loading it via io.BytesIO() and PIL Image.open() should succeed and produce an RGBA image with the same dimensions as the input.

**Validates: Requirements 4.3, 4.4**

### Property 4: Lighting Robustness

*For any* valid input image, applying brightness and contrast transformations (within reasonable ranges) should not cause the Background_Remover to fail or raise errors.

**Validates: Requirements 2.4**

### Property 5: Performance Constraint

*For any* input image with dimensions up to 1024x1024 pixels, the Background_Remover should complete processing within 5 seconds on CPU.

**Validates: Requirements 3.1**

### Property 6: Dimension Handling

*For any* image with dimensions up to 4096x4096 pixels, the Background_Remover should process it successfully and return an output with the same dimensions.

**Validates: Requirements 3.3**

### Property 7: Invalid Input Error Handling

*For any* corrupted or invalid image data (non-image bytes, truncated files, invalid headers), the Background_Remover should raise a ValueError with a descriptive message.

**Validates: Requirements 6.1**

### Property 8: Error Message Security

*For any* error raised by the Background_Remover, the error message should not contain absolute file system paths, API keys, or internal configuration values.

**Validates: Requirements 6.5**

## Error Handling

### Error Categories

1. **Input Validation Errors**
   - Invalid image format
   - Corrupted image data
   - Unsupported file type
   - Image dimensions exceed maximum

2. **Model Errors**
   - Model file not found
   - Model loading failure
   - Inference failure
   - ONNX runtime errors

3. **Resource Errors**
   - Insufficient memory
   - GPU out of memory
   - Timeout during processing

4. **System Errors**
   - File system errors
   - Permission errors
   - Network errors (during model download)

### Error Handling Strategy

```python
class BackgroundRemovalError(Exception):
    """Base exception for background removal errors."""
    pass

class InvalidImageError(BackgroundRemovalError):
    """Raised when input image is invalid or corrupted."""
    pass

class ModelError(BackgroundRemovalError):
    """Raised when model loading or inference fails."""
    pass

class ResourceError(BackgroundRemovalError):
    """Raised when system resources are insufficient."""
    pass
```

### Error Response Flow

```mermaid
graph TD
    A[Input Image] --> B{Valid Format?}
    B -->|No| C[InvalidImageError]
    B -->|Yes| D{Model Loaded?}
    D -->|No| E[ModelError]
    D -->|Yes| F{Sufficient Memory?}
    F -->|No| G[ResourceError]
    F -->|Yes| H[Process Image]
    H --> I{Success?}
    I -->|No| J[ModelError]
    I -->|Yes| K[Return Output]
    C --> L[Log Error]
    E --> L
    G --> L
    J --> L
    L --> M[Return Error Response]
```

### Error Handling Implementation

```python
def remove_background(self, image_bytes: bytes) -> bytes:
    """Remove background with comprehensive error handling."""
    try:
        # Validate input
        if not image_bytes or len(image_bytes) == 0:
            raise InvalidImageError("Empty image data provided")
        
        # Attempt to load image
        try:
            input_image = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise InvalidImageError(f"Invalid image format: {sanitize_error(e)}")
        
        # Check dimensions
        if max(input_image.size) > Config.MAX_IMAGE_DIMENSION:
            raise InvalidImageError(
                f"Image dimensions {input_image.size} exceed maximum "
                f"{Config.MAX_IMAGE_DIMENSION}x{Config.MAX_IMAGE_DIMENSION}"
            )
        
        # Ensure model is loaded
        self._ensure_session()
        
        # Process image
        try:
            output_image = remove(input_image, session=self.session)
        except MemoryError:
            raise ResourceError("Insufficient memory for image processing")
        except Exception as e:
            raise ModelError(f"Background removal failed: {sanitize_error(e)}")
        
        # Convert to bytes
        output_buffer = io.BytesIO()
        output_image.save(output_buffer, format="PNG")
        return output_buffer.getvalue()
        
    except BackgroundRemovalError:
        # Re-raise our custom errors
        raise
    except Exception as e:
        # Catch-all for unexpected errors
        logger.error(f"Unexpected error in background removal: {e}")
        raise ModelError(f"Unexpected error: {sanitize_error(e)}")

def sanitize_error(error: Exception) -> str:
    """Remove sensitive information from error messages."""
    message = str(error)
    # Remove absolute paths
    message = re.sub(r'/[^\s]+/', '<path>/', message)
    # Remove home directory references
    message = message.replace(os.path.expanduser('~'), '<home>')
    return message
```

### Graceful Degradation

When resources are constrained, the system will:

1. **Memory Constraints**: Use the lightweight u2netp model instead of u2net
2. **GPU Unavailable**: Fall back to CPU processing automatically
3. **Large Images**: Process at reduced resolution and upscale (if configured)

```python
def _handle_memory_constraint(self, image: Image.Image) -> Image.Image:
    """Process large images at reduced resolution if memory is constrained."""
    max_dim = max(image.size)
    if max_dim > 2048:
        # Reduce to 2048px max dimension
        scale = 2048 / max_dim
        new_size = (int(image.size[0] * scale), int(image.size[1] * scale))
        image_small = image.resize(new_size, Image.LANCZOS)
        
        # Process smaller image
        output_small = remove(image_small, session=self.session)
        
        # Upscale back to original size
        output = output_small.resize(image.size, Image.LANCZOS)
        return output
    return remove(image, session=self.session)
```

## Testing Strategy

### Dual Testing Approach

This feature requires both unit tests and property-based tests to ensure comprehensive coverage:

**Unit Tests** focus on:
- Specific example images (handwriting samples)
- Integration with the preprocessing pipeline
- Error conditions with known inputs
- Model initialization and configuration
- Logging and startup behavior

**Property-Based Tests** focus on:
- Universal properties across all valid inputs
- Format handling across different image types
- Robustness to input variations (brightness, dimensions)
- Error handling across various corruption types
- Output format consistency

### Property-Based Testing Configuration

**Library**: Use `hypothesis` for Python property-based testing

**Configuration**:
- Minimum 100 iterations per property test
- Each test tagged with reference to design property
- Custom strategies for generating valid/invalid images

**Example Test Structure**:

```python
from hypothesis import given, settings, strategies as st
from hypothesis.strategies import binary, integers
import pytest

@settings(max_examples=100)
@given(
    image_format=st.sampled_from(['PNG', 'JPEG', 'BMP']),
    width=integers(min_value=100, max_value=1024),
    height=integers(min_value=100, max_value=1024)
)
def test_property_1_format_acceptance(image_format, width, height):
    """
    Feature: local-background-removal, Property 1: Format Acceptance
    
    For any valid image in PNG, JPEG, JPG, or BMP format, 
    the Background_Remover should successfully process it 
    without raising a format-related error.
    """
    # Generate random image in specified format
    image = generate_random_image(width, height, image_format)
    image_bytes = image_to_bytes(image, image_format)
    
    # Should not raise format-related errors
    result = bg_remover.remove_background(image_bytes)
    
    # Verify result is valid
    assert result is not None
    assert len(result) > 0
```

### Unit Test Coverage

**Core Functionality Tests**:
- Test with actual handwriting images
- Test with remove.bg comparison images (if available)
- Test integration with CRNN pipeline
- Verify CRNN accuracy is maintained

**Error Handling Tests**:
- Empty input
- Corrupted PNG header
- Truncated JPEG file
- Non-image binary data
- Oversized images (>4096x4096)

**Configuration Tests**:
- Environment variable loading
- Default configuration values
- Model path configuration
- Device selection (CPU/GPU)

**Integration Tests**:
- Full /predict/ endpoint with background removal
- Concurrent request handling
- Model initialization at startup
- Graceful shutdown and cleanup

### Test Data Requirements

1. **Sample Images**:
   - 10-20 handwriting samples in various formats
   - Images with different backgrounds (white, colored, textured)
   - Images with varying lighting conditions
   - Edge cases: very small (100x100), very large (4000x4000)

2. **Ground Truth Data** (optional but recommended):
   - Handwriting images with manually-created alpha masks
   - Used to validate background removal quality
   - Compare output alpha channel with ground truth

3. **Corrupted Test Files**:
   - Truncated image files
   - Files with invalid headers
   - Non-image files (text, binary)

### Performance Testing

**Benchmarks**:
- Measure processing time for various image sizes
- Profile memory usage during processing
- Test concurrent request handling (5+ simultaneous requests)
- Compare CPU vs GPU performance

**Acceptance Criteria**:
- Single image (1024x1024): < 5 seconds on CPU
- Single image (1024x1024): < 1 second on GPU
- Memory usage: < 2GB peak per image
- Concurrent handling: 5+ requests without degradation

### Testing Commands

```bash
# Run all tests
pytest tests/ -v

# Run property-based tests only
pytest tests/test_properties.py -v

# Run with coverage
pytest tests/ --cov=background_remover --cov-report=html

# Run performance benchmarks
pytest tests/test_performance.py --benchmark-only

# Run integration tests
pytest tests/test_integration.py -v
```

### Continuous Integration

The test suite should be integrated into CI/CD pipeline:
- Run on every commit
- Fail build if any test fails
- Generate coverage reports
- Run performance benchmarks on main branch
- Alert if performance degrades by >10%

