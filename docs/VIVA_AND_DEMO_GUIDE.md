# Viva and Live Demo Preparation

Use this as a study guide, not a script to recite. Be ready to point to the matching
code and explain each step in your own words.

## One-minute project explanation

VeritasLens is a Streamlit image-analysis app. It accepts JPEG and PNG files and offers
two separate binary classification tasks: a fine-tuned ViT predicts real versus
AI-generated, and a CASIA + IMD2020 CNN predicts authentic versus manipulated. The app
validates uploads, checks provenance metadata, runs the selected model, and can display
ELA and create a PDF summary. The model scores solve different tasks and are not
interchangeable. Neither a prediction, metadata clue, nor ELA visualization proves an
image's origin or manipulation.

## Trace one upload through the code

1. `streamlit_app.py` receives the upload and stores it under a session identifier.
2. `run_analysis()` adapts the Streamlit upload and calls `DetectionService`.
3. The service validates and decodes the file, then inspects C2PA and EXIF/XMP metadata.
4. It loads the original image and sends it through the selected model's preprocessing
   and inference path. ELA is generated as a separate visual artifact; it is not fed as
   a second model input.
5. The service returns a task-specific label, score, threshold, metadata findings, and
   limitation notice. Streamlit renders the result and optional PDF download.
6. Clear Session removes the session's temporary files.

Useful code to open during the viva: `streamlit_app.py`,
`src/services/detection_service.py`, `src/models/model_loader.py`,
`src/models/predictor.py`, `src/models/huggingface_image_classifier.py`,
`src/preprocessing/image_normalizer.py`, and `config.py`.

## Explain the models

### Fine-tuned ViT v9

- Task: real photo (`0`) versus AI-generated (`1`); the positive score is the model's
  softmax probability for its `FAKE` label.
- A Vision Transformer divides an image into patches and uses self-attention to model
  relationships across the image. The Hugging Face image processor paired with the
  fine-tuned checkpoint performs the model-specific resizing and normalization.
- The app's current decision threshold is `0.65`. The archived v9 metrics report
  `94.26%` accuracy and `0.9864` ROC-AUC on 8,993 test images. The archive does not
  include a test manifest, so do not claim independently verified source-group separation.

### CASIA + IMD2020 CNN v4

- Task: authentic (`0`) versus manipulated (`1`); its positive score is the sigmoid
  probability for manipulated.
- The repository's custom CNN definition uses four convolution blocks with 32, 64, 128,
  and 256 filters, followed by dense layers and a one-unit sigmoid output. Convolutions
  learn local texture patterns; pooling reduces spatial size; dropout and batch
  normalization support training stability and regularization.
- The active v4 weights are packaged separately. Its archived metrics report `61.90%`
  accuracy, `0.6795` ROC-AUC, and only `31.81%` precision at threshold `0.31` on 1,399
  test images. The low precision means many positive predictions were false positives
  in that test run. The archive does not include its test manifest.

## Evaluation facts to remember

- ViT v9 at threshold `0.65`: 94.26% accuracy, 0.9864 ROC-AUC, and
  `TN / FP / FN / TP = 4,290 / 208 / 308 / 4,187` on 8,993 test images.
- CNN v4 at threshold `0.31`: 61.90% accuracy, 0.6795 ROC-AUC, and
  `TN / FP / FN / TP = 671 / 418 / 115 / 195` on 1,399 test images.
- Both archives lack test manifests, so avoid making claims about independent source
  groups or generalization beyond the reported test results.
- The latest recorded run before the v9/v4 archive-loader changes had 199 tests pass
  and 83% aggregate `src/` line coverage. Most inference is mocked; rerun the suite to
  verify the new archive-loading code. These results are not real-world accuracy or
  cloud-deployment tests.

## Provenance and ELA

- C2PA can provide signed provenance assertions; only a trusted manifest with the
  configured trust anchors can be treated as verified provenance.
- EXIF/XMP generator strings are editable and spoofable, so the app presents them as
  clues. Missing metadata is not evidence that an image is authentic.
- ELA recompresses an image and visualizes pixel differences. Different compression
  histories can cause bright regions; those regions are not proof of manipulation.

## Suggested live demonstration

1. Start the supported app with `streamlit run streamlit_app.py`.
2. Upload a small JPEG or PNG and point out the uploaded/ready state.
3. Select the ViT and run analysis. Explain the visible waiting state, label, positive
   class, threshold, and limitation notice.
4. Show the original and ELA separately; explain that ELA is an aid, not proof.
5. Download the PDF summary, then clear the session and explain temporary-file cleanup.
6. If the CASIA v4 checkpoint is available, run it as a separate task and explain why its
   score is not comparable to the ViT score. Be ready to explain the v4 test metrics and
   their low precision without presenting them as a guarantee for new images.

For live modification practice, change a harmless UI message or a configuration value,
explain the effect, and show the app response. Practice the edit in advance, but make the
change independently during the assessed demo.

## Questions to rehearse

1. **Why use separate models?** Their labels and training data represent different
   questions: synthetic origin versus image manipulation.
2. **Why separate train, validation, and test by source group?** Near-related images or
   generator sources in multiple partitions can leak cues and inflate test performance.
3. **What does ROC-AUC tell you?** How well scores rank positive cases above negative
   cases across thresholds; it does not choose the deployed operating point by itself.
4. **Why report precision and recall with accuracy?** They expose different false
   positive and false negative tradeoffs that accuracy can hide.
5. **Why can an AI image be misclassified as real?** The model may not generalize to an
   unseen generator or image pipeline; its held-out source results show that variation.
6. **Does a high score mean the model is certain?** No. It is a model score, not a
   calibrated probability of truth or forensic certainty.
7. **What happens if the checkpoint is missing?** The app reports the selected model as
   unavailable; it must not invent a prediction or silently substitute a mock result.
