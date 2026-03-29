# Implementation Plan: Local Background Removal

## Overview

This plan implements a local AI-based background removal system using the rembg library with U2-Net model to replace the external remove.bg API. The implementation follows a modular approach with separate configuration, background removal logic, and integration into the existing FastAPI application.

## Tasks

- [x] 1. Set up project dependencies and configuration
  - Add rembg library to requirements.txt with version pinning
  - Create config.py module with environment variable support for model configuration
  - Add logging configuration for background removal operations
  - _Requirements: 5.1, 5.2, 8.1, 8.2, 8.5_

- [ ] 2. Implement BackgroundRemover class
  - [x] 2.1 Create background_remover.py module with BackgroundRemover class
    - Implement __init__ method with model_name and device parameters
    - Implement lazy loading pattern with _ensure_session method
    - Implement get_model_info method for diagnostics
    - _Requirements: 5.1, 5.3_
  
  - [ ]* 2.2 Write property test for format acceptance
    - **Property 1: Format Acceptance**
    - **Validates: Requirements 1.1**
  
  - [x] 2.3 Implement remove_background method with core logic
    - Accept image bytes as input parameter
    - Validate input is not empty
    - Load image using PIL and io.BytesIO
    - Call rembg.remove with session
    - Convert output to PNG bytes
    - Return bytes in RGBA format
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_
  
  - [ ]* 2.4 Write property test for RGBA output format
    - **Property 2: RGBA Output Format**
    - **Validates: Requirements 1.2**
  
  - [ ]* 2.5 Write property test for output round-trip compatibility
    - **Property 3: Output Round-Trip Compatibility**
    - **Validates: Requirements 4.3, 4.4**

- [ ] 3. Implement error handling and validation
  - [x] 3.1 Add custom exception classes
    - Create BackgroundRemovalError base exception
    - Create InvalidImageError for input validation failures
    - Create ModelError for model loading and inference failures
    - Create ResourceError for memory and resource issues
    - _Requirements: 6.1, 6.2, 6.3, 6.4_
  
  - [x] 3.2 Implement input validation in remove_background
    - Check for empty or None input
    - Validate image format using PIL
    - Check image dimensions against MAX_IMAGE_DIMENSION
    - Raise InvalidImageError with descriptive messages
    - _Requirements: 6.1_
  
  - [x] 3.3 Implement error sanitization function
    - Create sanitize_error function to remove sensitive paths
    - Remove absolute file system paths from error messages
    - Remove home directory references
    - Remove any API keys or tokens from messages
    - _Requirements: 6.5_
  
  - [ ]* 3.4 Write property test for invalid input error handling
    - **Property 7: Invalid Input Error Handling**
    - **Validates: Requirements 6.1**
  
  - [ ]* 3.5 Write property test for error message security
    - **Property 8: Error Message Security**
    - **Validates: Requirements 6.5**

- [ ] 4. Implement resource management and performance optimization
  - [x] 4.1 Add dimension checking and handling
    - Validate image dimensions up to 4096x4096
    - Implement graceful handling for oversized images
    - _Requirements: 3.3, 7.5_
  
  - [x] 4.2 Add GPU/CPU device selection logic
    - Check for CUDA availability in _ensure_session
    - Fall back to CPU if GPU unavailable
    - Log device selection at initialization
    - _Requirements: 3.2_
  
  - [ ]* 4.3 Write property test for dimension handling
    - **Property 6: Dimension Handling**
    - **Validates: Requirements 3.3**
  
  - [ ]* 4.4 Write property test for lighting robustness
    - **Property 4: Lighting Robustness**
    - **Validates: Requirements 2.4**

- [x] 5. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Integrate with existing FastAPI application
  - [ ] 6.1 Add startup event handler to app.py
    - Create global bg_remover instance variable
    - Implement startup_event function with BackgroundRemover initialization
    - Load configuration from Config class
    - Log successful initialization with model info
    - Handle initialization failures and prevent startup
    - _Requirements: 5.1, 5.2, 5.5, 6.2, 8.5_
  
  - [ ] 6.2 Replace remove_background function in app.py
    - Remove remove.bg API code and REMOVE_BG_API_KEY
    - Replace with call to bg_remover.remove_background
    - Maintain identical function signature (bytes -> bytes)
    - _Requirements: 1.3, 1.4, 4.1, 4.2_
  
  - [ ] 6.3 Add error handling to /predict/ endpoint
    - Catch BackgroundRemovalError exceptions
    - Return descriptive error messages to client
    - Log errors with full details for debugging
    - _Requirements: 6.1, 6.3, 6.5_
  
  - [ ]* 6.4 Write integration test for /predict/ endpoint
    - Test full flow with background removal
    - Verify CRNN pipeline still works correctly
    - Test error responses for invalid inputs
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

- [ ] 7. Add comprehensive unit tests
  - [ ]* 7.1 Write unit tests for BackgroundRemover class
    - Test initialization with different model names
    - Test lazy loading behavior
    - Test get_model_info method
    - Test with actual handwriting sample images
    - _Requirements: 5.1, 5.3_
  
  - [ ]* 7.2 Write unit tests for error handling
    - Test empty input handling
    - Test corrupted image handling
    - Test oversized image handling
    - Test model loading failure scenarios
    - _Requirements: 6.1, 6.2, 6.3, 6.4_
  
  - [ ]* 7.3 Write unit tests for configuration
    - Test environment variable loading
    - Test default configuration values
    - Test configuration validation
    - _Requirements: 8.1, 8.2_

- [ ] 8. Add performance testing and optimization
  - [ ]* 8.1 Write performance benchmark tests
    - Measure processing time for various image sizes
    - Test with images up to 1024x1024 pixels
    - Verify processing completes within 5 seconds on CPU
    - Profile memory usage during processing
    - _Requirements: 3.1, 7.2_
  
  - [ ]* 8.2 Write property test for performance constraint
    - **Property 5: Performance Constraint**
    - **Validates: Requirements 3.1**
  
  - [ ]* 8.3 Write concurrent request handling tests
    - Test with 5+ simultaneous requests
    - Verify no degradation in performance
    - Check memory usage under concurrent load
    - _Requirements: 3.4, 7.1, 7.3_

- [ ] 9. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property-based tests use hypothesis library with minimum 100 iterations
- The rembg library will auto-download the U2-Net model on first use (~176MB)
- All error messages must be sanitized to remove sensitive information
- The implementation maintains backward compatibility with the existing preprocessing pipeline
