"""
Unit tests for the remove_background method.

This test file verifies the core functionality of the BackgroundRemover.remove_background
method, including input validation, image processing, and error handling.
"""

import io
import pytest
from PIL import Image
from background_remover import BackgroundRemover, InvalidImageError, ModelError, ResourceError


class TestRemoveBackground:
    """Test suite for BackgroundRemover.remove_background method."""
    
    @pytest.fixture
    def bg_remover(self):
        """Create a BackgroundRemover instance for testing."""
        return BackgroundRemover(model_name="u2net", device="cpu")
    
    def create_test_image(self, width=100, height=100, format="PNG"):
        """Helper to create a test image in memory."""
        img = Image.new("RGB", (width, height), color="white")
        buffer = io.BytesIO()
        img.save(buffer, format=format)
        return buffer.getvalue()
    
    def test_empty_input_raises_error(self, bg_remover):
        """Test that empty input raises InvalidImageError."""
        with pytest.raises(InvalidImageError, match="Empty image data provided"):
            bg_remover.remove_background(b"")
    
    def test_none_input_raises_error(self, bg_remover):
        """Test that None input raises InvalidImageError."""
        with pytest.raises(InvalidImageError, match="Empty image data provided"):
            bg_remover.remove_background(None)
    
    def test_invalid_image_data_raises_error(self, bg_remover):
        """Test that invalid image data raises InvalidImageError."""
        with pytest.raises(InvalidImageError, match="Invalid image format"):
            bg_remover.remove_background(b"not an image")
    
    def test_valid_png_returns_bytes(self, bg_remover):
        """Test that valid PNG input returns bytes output."""
        image_bytes = self.create_test_image(format="PNG")
        result = bg_remover.remove_background(image_bytes)
        
        assert isinstance(result, bytes)
        assert len(result) > 0
    
    def test_output_is_valid_png(self, bg_remover):
        """Test that output can be loaded as a valid PNG image."""
        image_bytes = self.create_test_image(format="PNG")
        result = bg_remover.remove_background(image_bytes)
        
        # Verify output can be loaded as an image
        output_image = Image.open(io.BytesIO(result))
        assert output_image.format == "PNG"
    
    def test_output_is_rgba(self, bg_remover):
        """Test that output image is in RGBA format."""
        image_bytes = self.create_test_image(format="PNG")
        result = bg_remover.remove_background(image_bytes)
        
        output_image = Image.open(io.BytesIO(result))
        assert output_image.mode == "RGBA"
    
    def test_output_dimensions_match_input(self, bg_remover):
        """Test that output dimensions match input dimensions."""
        width, height = 200, 150
        image_bytes = self.create_test_image(width=width, height=height, format="PNG")
        result = bg_remover.remove_background(image_bytes)
        
        output_image = Image.open(io.BytesIO(result))
        assert output_image.size == (width, height)
    
    def test_jpeg_input_accepted(self, bg_remover):
        """Test that JPEG input is accepted and processed."""
        image_bytes = self.create_test_image(format="JPEG")
        result = bg_remover.remove_background(image_bytes)
        
        assert isinstance(result, bytes)
        assert len(result) > 0
        
        # Output should still be PNG
        output_image = Image.open(io.BytesIO(result))
        assert output_image.format == "PNG"
    
    def test_session_lazy_loading(self, bg_remover):
        """Test that session is lazy-loaded on first use."""
        # Session should not be loaded initially
        assert bg_remover.session is None
        
        # Process an image
        image_bytes = self.create_test_image(format="PNG")
        bg_remover.remove_background(image_bytes)
        
        # Session should now be loaded
        assert bg_remover.session is not None
    
    def test_session_reused_across_calls(self, bg_remover):
        """Test that session is reused across multiple calls."""
        image_bytes = self.create_test_image(format="PNG")
        
        # First call
        bg_remover.remove_background(image_bytes)
        session1 = bg_remover.session
        
        # Second call
        bg_remover.remove_background(image_bytes)
        session2 = bg_remover.session
        
        # Should be the same session object
        assert session1 is session2
    
    def test_oversized_image_raises_error(self, bg_remover):
        """Test that images exceeding MAX_IMAGE_DIMENSION raise InvalidImageError."""
        from config import Config
        
        # Create an image that exceeds the maximum dimension
        oversized_dimension = Config.MAX_IMAGE_DIMENSION + 100
        image_bytes = self.create_test_image(width=oversized_dimension, height=100, format="PNG")
        
        with pytest.raises(InvalidImageError, match="exceed maximum allowed dimension"):
            bg_remover.remove_background(image_bytes)
    
    def test_max_dimension_image_accepted(self, bg_remover):
        """Test that images at exactly MAX_IMAGE_DIMENSION are accepted."""
        from config import Config
        
        # Create an image at the maximum allowed dimension
        # Use a smaller size for testing to avoid memory issues
        max_dim = min(Config.MAX_IMAGE_DIMENSION, 1000)
        image_bytes = self.create_test_image(width=max_dim, height=max_dim, format="PNG")
        
        result = bg_remover.remove_background(image_bytes)
        assert isinstance(result, bytes)
        assert len(result) > 0
