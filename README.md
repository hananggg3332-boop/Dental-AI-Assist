# Dental AI Assist

A prototype that marks findings on dental X-rays with YOLOv8, in four classes. Work in progress.

**No accuracy is reported yet.** The first model was validated on images that repeat its training images, so its score does not show how it does on new patients. A score goes here only after training on a clean split and testing on images the model has never seen.

This is a student project, not a medical device.

## What is here

- `ai-service/scripts/01_first_inference.py`: runs the first model on images and saves marked copies
- `notebooks/`: dataset audit, label check and training with a clean split, for Google Colab

The model weights and the X-rays are not in this repository.

## Next steps

1. Run `notebooks/colab_01_dataset_audit.ipynb` to check the files and class counts.
2. Run `notebooks/colab_03_train_B1.ipynb` on a Colab GPU. It already groups near-identical images, so copies cannot land in two parts, and splits 70% training, 15% validation and 15% test.
3. Measure once on the test part, per class, and write the result here.
4. Build the API only after step 3.

## Before any release

- Check the licence of each dataset and of Ultralytics YOLOv8 (AGPL-3.0).
- Do not upload X-rays with patient names or numbers.
