# Automated Test Run Evidence

**Run date:** 2026-12-06  
**Environment:** project `.venv`, Python 3.14.4  
**Command:** `.venv/bin/pytest tests/ -q --cov=src --cov-report=term-missing`

This run predates integration of the ViT v9 and CNN v4 ZIP archives. The latest model
archive extraction and loading changes have not been covered by a subsequent test run.

## Result

- **199 tests passed** in 47.50 seconds.
- **83% total line coverage** across `src/` (1,833 statements, 308 missed).
- High coverage in core paths included 97% for `detection_service.py`, 98% for
  `ela_generator.py`, 93% for `report_service.py`, and 79% for `file_validator.py`.

The suite uses synthetic images and mocked predictions for application-flow tests. It
covers image validation, preprocessing, ELA, metadata, prediction formatting, report
generation, session cleanup, and dataset utilities. The `Streamlit` tests exercise its
upload adapter and analysis service flow.

## What this run does not establish

- It does not measure accuracy on real uploaded images or load the production checkpoints.
- It does not automate browser interactions with the embedded theme or prove a
  Streamlit Community Cloud deployment.
- The older Flask API tests remain in the suite because those legacy modules are still
  present; they are not evidence that Flask is the supported application UI.

Coverage is not uniform: `model_loader.py` was at 66% and the Hugging Face adapter at
30% in this run. The 83% aggregate should not be interpreted as 83% coverage of every
model or of the deployed application.
