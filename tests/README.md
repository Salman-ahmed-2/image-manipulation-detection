# Automated Test Suite (`tests/`)

This directory contains the automated test suite executed via `pytest`. The supported
application is Streamlit; `test_streamlit_app.py` covers its upload adapter and analysis
service flow. `test_api.py` covers legacy Flask routes that remain in the source tree.

## Test Organization

```
tests/
├── conftest.py                # Pytest fixtures and synthetic image generators
├── test_streamlit_app.py      # Streamlit upload adapter and analysis workflow
├── test_api.py                # Legacy Flask API tests
├── test_dataset.py            # Dataset inventory and splitting logic tests
├── test_ela.py                # ELA recompression and contrast scaling tests
├── test_file_validation.py    # Magic bytes, extension, and payload boundary tests
├── test_models.py             # CNN and MobileNetV2 architecture tests
├── test_prediction.py         # Prediction probability scoring tests
└── test_preprocessing.py      # Resizing, colorspace, and normalization tests
```

The current inventory has 17 `test_*.py` modules. The latest recorded run and its
limitations are documented in [`docs/testing/TEST_RUN_RESULTS.md`](../docs/testing/TEST_RUN_RESULTS.md).

## Running Tests

```bash
# Execute full test suite
pytest tests/ -v

# Run with code coverage report
pytest tests/ --cov=src --cov-report=term-missing --cov-report=html

# Run specific test module
pytest tests/test_ela.py -v
```

## Testing Ground Rules
- **Synthetic Data Only:** Tests must never depend on the physical presence of the CASIA datasets. All test images must be generated programmatically in-memory using `PIL.Image.new()`.
- **Test data:** Tests use synthetic inputs and mocks; they do not establish model
  accuracy on real-world images or verify a live Streamlit Cloud deployment.
- **Pre-Commit Enforcement:** All tests must pass before pushing commits to Git.
