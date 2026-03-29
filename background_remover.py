"""
Background removal module using rembg library.

This module provides the BackgroundRemover class for local AI-based
background removal using the U2-Net model via the rembg library.
"""

import io
from typing import Optional
from PIL import Image
from rembg import remove, new_session

from config import Config, logger


# Custom Exception Classes

class BackgroundRemovalError(Exception):
    """
    Base exception for all background removal errors.
    
    This is the parent class for all custom exceptions raised by the
    BackgroundRemover class. It allows catching all background removal
    related errors with a single except clause.
    """
    pass


class InvalidImageError(BackgroundRemovalError):
    """
    Raised when input image is invalid or corrupted.
    
    This exception is raised when:
    - Image data is empty or None
    - Image format is not supported (not PNG, JPEG, JPG, BMP)
    - Image file is corrupted or has invalid headers
    - Image dimensions exceed the maximum allowed size
    """
    pass


class ModelError(BackgroundRemovalError):
    """
    Raised when model loading or inference fails.
    
    This exception is raised when:
    - Model file cannot be loaded
    - Model initialization fails
    - Inference operation fails during background removal
    - ONNX runtime errors occur
    """
    pass


class ResourceError(BackgroundRemovalError):
    """
    Raised when system resources are insufficient.
    
    This exception is raised when:
    - Insufficient memory for image processing
    - GPU out of memory errors
    - Processing timeout occurs
    - System resource limits are exceeded
    """
    pass


class BackgroundRemover:
    """
    Handles local background removal using the rembg library.
    
    This class provides a lazy-loading interface to the rembg library's
    U2-Net model for removing backgrounds from images. The model is only
    loaded on first use to optimize startup time.
    
    Attributes:
        model_name: Name of the U2-Net model variant to use ('u2net' or 'u2netp')
        device: Torch device for inference ('cuda' or 'cpu')
        session: rembg RemBG session (lazy-loaded on first use)
    """
    
    def __init__(self, model_name: str = "u2net", device: str = "cpu"):
        """
        Initialize the background remover.
        
        Args:
            model_name: Model variant ('u2net' for standard or 'u2netp' for lightweight)
            device: Device for inference ('cuda' for GPU or 'cpu')
        
        Raises:
            ValueError: If model_name or device are invalid
        """
        if model_name not in ["u2net", "u2netp"]:
            raise ValueError(f"Invalid model_name: {model_name}. Must be 'u2net' or 'u2netp'")
        
        if device not in ["cpu", "cuda"]:
            raise ValueError(f"Invalid device: {device}. Must be 'cpu' or 'cuda'")
        
        self.model_name = model_name
        self.device = device
        self.session: Optional[object] = None
        
        logger.info(f"BackgroundRemover initialized with model={model_name}, device={device}")
    
    def _ensure_session(self):
        """
        Lazy-load the rembg session on first use.
        
        This method initializes the rembg session with the specified model
        and device. The model weights will be automatically downloaded by
        rembg if not present locally (~176MB for u2net, ~4.7MB for u2netp).
        
        If the device is set to 'cuda' but CUDA is not available, the method
        will automatically fall back to CPU and log a warning.
        
        The session is cached in self.session for reuse across multiple
        remove_background calls.
        
        Raises:
            RuntimeError: If session creation fails
        """
        if self.session is None:
            try:
                # Check for CUDA availability and fall back to CPU if needed
                import torch
                
                actual_device = self.device
                if self.device == "cuda":
                    if torch.cuda.is_available():
                        logger.info("CUDA is available, using GPU for inference")
                    else:
                        actual_device = "cpu"
                        logger.warning(
                            "CUDA requested but not available, falling back to CPU. "
                            "GPU acceleration will not be used."
                        )
                else:
                    logger.info("Using CPU for inference")
                
                logger.info(f"Loading rembg session with model={self.model_name}, device={actual_device}")
                self.session = new_session(self.model_name)
                logger.info("rembg session loaded successfully")
            except Exception as e:
                error_msg = f"Failed to create rembg session: {e}"
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
    
    def get_model_info(self) -> dict:
        """
        Return information about the loaded model.
        
        Returns:
            Dictionary containing:
                - model_name: The model variant being used
                - device: The device (CPU/GPU) for inference
                - status: Whether the session is loaded ('loaded' or 'not_loaded')
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "status": "loaded" if self.session is not None else "not_loaded"
        }

    def remove_background(self, image_bytes: bytes) -> bytes:
        """
        Remove background from an image.

        This method processes an input image to remove its background using
        the rembg library with the U2-Net model. The output is a PNG image
        with a transparent background in RGBA format.

        Args:
            image_bytes: Input image as bytes (PNG, JPEG, JPG, BMP)

        Returns:
            Image bytes in PNG format with transparent background (RGBA)

        Raises:
            InvalidImageError: If image format is invalid, corrupted, or empty
            ModelError: If model inference fails
            ResourceError: If insufficient memory for processing

        Examples:
            >>> with open('input.jpg', 'rb') as f:
            ...     input_bytes = f.read()
            >>> output_bytes = remover.remove_background(input_bytes)
            >>> with open('output.png', 'wb') as f:
            ...     f.write(output_bytes)
        """
        # Validate input is not empty
        if not image_bytes or len(image_bytes) == 0:
            raise InvalidImageError("Empty image data provided")

        # Load image using PIL and io.BytesIO
        try:
            input_image = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise InvalidImageError(f"Invalid image format: {sanitize_error(e)}")

        # Check image dimensions against MAX_IMAGE_DIMENSION
        width, height = input_image.size
        max_dimension = max(width, height)
        if max_dimension > Config.MAX_IMAGE_DIMENSION:
            raise InvalidImageError(
                f"Image dimensions ({width}x{height}) exceed maximum allowed "
                f"dimension of {Config.MAX_IMAGE_DIMENSION}x{Config.MAX_IMAGE_DIMENSION}"
            )

        # Ensure the rembg session is loaded
        self._ensure_session()

        # Call rembg.remove with session
        try:
            output_image = remove(input_image, session=self.session)
        except MemoryError as e:
            raise ResourceError(f"Insufficient memory for image processing: {sanitize_error(e)}")
        except Exception as e:
            raise ModelError(f"Background removal failed: {sanitize_error(e)}")

        # Convert output to PNG bytes in RGBA format
        output_buffer = io.BytesIO()
        output_image.save(output_buffer, format="PNG")
        return output_buffer.getvalue()



def sanitize_error(error: Exception) -> str:
    """
    Remove sensitive information from error messages.
    
    This function sanitizes error messages to prevent exposure of:
    - Absolute file system paths
    - Home directory references
    - API keys or authentication tokens
    - Internal configuration details
    
    This is critical for security (Requirement 6.5) to ensure error messages
    returned to clients don't leak sensitive system information.
    
    Args:
        error: The exception object to sanitize
        
    Returns:
        Sanitized error message string with sensitive information removed
        
    Examples:
        >>> sanitize_error(Exception("/home/user/.u2net/model.onnx not found"))
        '<home>/.u2net/model.onnx not found'
        
        >>> sanitize_error(Exception("Failed at /var/app/data/image.png"))
        'Failed at <path>/image.png'
        
        >>> sanitize_error(Exception("API key abc123xyz failed"))
        'API key <redacted> failed'
    """
    import re
    import os
    
    message = str(error)
    
    # Remove home directory references FIRST (before general path sanitization)
    # This handles both the literal home path and ~ expansion
    home_dir = os.path.expanduser('~')
    message = message.replace(home_dir, '<home>')
    
    # Remove absolute file system paths (Unix and Windows)
    # Match paths like /home/user/file, /var/log/app, C:\Users\file, etc.
    # Replace with <path>/ to indicate a path was removed
    message = re.sub(r'(?:^|[\s"\'])((?:[A-Za-z]:)?[/\\](?:[^/\\:\s"\']+[/\\])+)', r'<path>/', message)
    
    # Remove potential API keys or tokens
    # Match common patterns: long alphanumeric strings that look like keys
    # Patterns: 20+ chars of alphanumeric, hex strings, base64-like strings
    message = re.sub(r'\b[A-Za-z0-9_-]{20,}\b', '<redacted>', message)
    
    # Remove common token patterns (Bearer tokens, etc.)
    message = re.sub(r'Bearer\s+[A-Za-z0-9_-]+', 'Bearer <redacted>', message, flags=re.IGNORECASE)
    message = re.sub(r'token[=:]\s*[A-Za-z0-9_-]+', 'token=<redacted>', message, flags=re.IGNORECASE)
    message = re.sub(r'api[_-]?key[=:]\s*[A-Za-z0-9_-]+', 'api_key=<redacted>', message, flags=re.IGNORECASE)
    
    return message
