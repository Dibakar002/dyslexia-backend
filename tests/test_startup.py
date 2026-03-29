"""
Tests for application startup event handler.

This module tests the startup event handler that initializes the
BackgroundRemover on application startup.
"""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


def test_startup_event_success():
    """
    Test that startup event successfully initializes BackgroundRemover.
    
    This test verifies that:
    1. Config.log_config() is called
    2. BackgroundRemover is initialized with correct parameters
    3. Model info is logged
    4. No exceptions are raised
    """
    # Import app module to trigger startup
    with patch('app.BackgroundRemover') as mock_bg_remover_class, \
         patch('app.Config') as mock_config, \
         patch('app.logger') as mock_logger:
        
        # Setup mock configuration
        mock_config.MODEL_NAME = "u2net"
        mock_config.DEVICE = "cpu"
        mock_config.log_config = MagicMock()
        
        # Setup mock BackgroundRemover instance
        mock_bg_remover_instance = MagicMock()
        mock_bg_remover_instance.get_model_info.return_value = {
            'model_name': 'u2net',
            'device': 'cpu',
            'status': 'not_loaded'
        }
        mock_bg_remover_class.return_value = mock_bg_remover_instance
        
        # Import and create test client (triggers startup)
        from app import app
        client = TestClient(app)
        
        # Verify Config.log_config was called
        mock_config.log_config.assert_called_once()
        
        # Verify BackgroundRemover was initialized with correct parameters
        mock_bg_remover_class.assert_called_once_with(
            model_name="u2net",
            device="cpu"
        )
        
        # Verify model info was retrieved
        mock_bg_remover_instance.get_model_info.assert_called_once()
        
        # Verify success was logged
        assert any(
            'Background remover initialized successfully' in str(call)
            for call in mock_logger.info.call_args_list
        )


def test_startup_event_failure():
    """
    Test that startup event handles initialization failures correctly.
    
    This test verifies that:
    1. Initialization errors are caught
    2. Error is logged with full details
    3. Exception is re-raised to prevent startup
    """
    with patch('app.BackgroundRemover') as mock_bg_remover_class, \
         patch('app.Config') as mock_config, \
         patch('app.logger') as mock_logger:
        
        # Setup mock configuration
        mock_config.MODEL_NAME = "u2net"
        mock_config.DEVICE = "cpu"
        mock_config.log_config = MagicMock()
        
        # Make BackgroundRemover initialization fail
        mock_bg_remover_class.side_effect = RuntimeError("Model file not found")
        
        # Import app and expect startup to fail
        with pytest.raises(RuntimeError, match="Model file not found"):
            from app import app
            client = TestClient(app)
        
        # Verify error was logged
        assert any(
            'Failed to initialize background remover' in str(call)
            for call in mock_logger.error.call_args_list
        )


def test_startup_event_sets_global_bg_remover():
    """
    Test that startup event sets the global bg_remover variable.
    
    This test verifies that the global bg_remover instance is properly
    set during startup and can be accessed by other parts of the application.
    """
    with patch('app.BackgroundRemover') as mock_bg_remover_class, \
         patch('app.Config') as mock_config:
        
        # Setup mock configuration
        mock_config.MODEL_NAME = "u2net"
        mock_config.DEVICE = "cpu"
        mock_config.log_config = MagicMock()
        
        # Setup mock BackgroundRemover instance
        mock_bg_remover_instance = MagicMock()
        mock_bg_remover_instance.get_model_info.return_value = {
            'model_name': 'u2net',
            'device': 'cpu',
            'status': 'not_loaded'
        }
        mock_bg_remover_class.return_value = mock_bg_remover_instance
        
        # Import and create test client
        from app import app, bg_remover
        client = TestClient(app)
        
        # Verify bg_remover is set
        assert bg_remover is not None
        assert bg_remover == mock_bg_remover_instance
