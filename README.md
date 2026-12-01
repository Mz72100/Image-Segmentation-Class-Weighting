# Does class weighting improve rare-class recall?

Zubair, individual project. Five-class semantic segmentation with the labels 0 background, 1 person, 2 car, 3 chair and 4 clock.

## What the notebook investigates

I train one U-Net with a ResNet-18 encoder under three cross-entropy class weightings: uniform, the square root of the inverse training-pixel share, and the inverse share with a ceiling. Each weighting is trained with three seeds. The split, the crop stream, the update budget, the optimiser, the initial weights per seed and the evaluation are the same for every run, so the weight vector is the only thing that differs. I ask whether weighting raises recall on the rare classes and what it costs in precision and IoU. A pretrained torchvision DeepLabV3-MobileNetV3, applied without training, gives a reference on person, car and chair.

## Files

| File | Purpose |
|---|---|
| `Zubair-class-weighting.ipynb` | the whole study, run from top to bottom |
| `weightseg.py`, `weightviz.py` | the two modules; the notebook writes them itself, the copies here are identical |
| `gemini/`, `Gemini-images.zip` | ten generated test images with `prompts.txt` and `provenance.txt`; the ZIP holds the same images for upload |
| `requirements.txt` | packages the code imports |

## Running on Colab

1. Open `Zubair-class-weighting.ipynb` in Colab and choose Runtime, Change runtime type, T4 GPU.
2. Upload `RMDS_segmentation_dataset_semA_2026.zip` and `Gemini-images.zip` to the session files (the folder icon on the left). If either is missing, the data cell asks for it before anything slow starts.
3. Choose Runtime, Run all. Nothing else needs to be set.
4. The last cell zips `evidence/` and starts the browser download. Keep that ZIP, because Colab deletes session files when the runtime is recycled.

`START_CLEAN = True` in the configuration cell removes `evidence/` and `checkpoints/` from the working folder first, so every output comes from the current run. If the session disconnects during training, set it to `False` and run all again. A finished run is reused only when its saved configuration stamp matches the current plan and split, and its epoch log is printed again from the saved history.

The timing cell (section 5.2) prints the projected runtime before training starts, together with the budget it is compared against. In the saved run the pilot measured 0.032 seconds per update and 0.013 seconds per validation image, and projected 29.006 minutes for the whole notebook against the budget of 150 minutes set in the plan. The run used a Colab NVIDIA L4 GPU, not the T4 the plan was sized for. Training of all 9 runs took 26.8 min and the last cell printed a session time of 27.8 min.

## Run order inside the notebook

1. Install check, then the two module cells and the configuration (`Plan`).
2. Data: locate the ZIP, decode the annotations, audit them, screen for near-duplicates, split by image.
3. Exploratory analysis on the training split.
4. Class weights from the training masks.
5. Training crops and the timing pilot.
6. Training of every weighting and seed, with the per-epoch log.
7. Selection on validation only, written to `selection.json`.
8. Test scoring, summary table and paired bootstrap.
9. Printed facts for the discussion.
10. Pretrained reference.
11. Inference on one ordinary image file, then on the Gemini images.
12. Evidence package.

## Outputs written by a run

Everything is under `evidence/`, and `evidence_bundle.zip` is that folder zipped.

| File | Content |
|---|---|
| `plan.json`, `environment.json` | every setting with its fingerprint; Python, package versions and GPU name of the session |
| `audit.json`, `per_image.csv` | annotation audit; pixel counts per label for every image |
| `duplicates.json` | hash type, threshold, near-duplicate groups and the closest pairs |
| `split.json`, `split_class_table.csv` | train, validation and test image ids; class support per split |
| `class_weights.csv` | training pixel shares and the weight vector of each arm |
| `timing_pilot.json` | measured seconds per update and the projected runtime |
| `runs/<arm>-s<seed>/history.json` | per-epoch loss and validation scores, best epoch, configuration stamp |
| `runs/<arm>-s<seed>/val_confusions.npz`, `test_confusions.npz` | one 5x5 pixel confusion matrix per image at original resolution |
| `training_history.csv` | all epochs of all runs in one table |
| `selection.json`, `validation_per_class.csv`, `selected_model.pt` | the rule, the chosen arm and seed, validation IoU per class, the chosen checkpoint |
| `test_runs.csv`, `test_summary.csv` | test scores per run; seed mean and SD per class and arm |
| `bootstrap.csv`, `effect_sizes.csv` | paired image bootstrap of each arm against the control; differences beside seed SD |
| `unlabelled_candidates.csv` | test images where a class is predicted over a large area with no reference pixels |
| `comparator.csv`, `comparator.json`, `comparator_confusions.npz` | scores and details of the pretrained reference |
| `inference_demo/` | input, label map and overlay of the single-image demonstration |
| `gemini/` | label map and overlay for every Gemini image, and `predicted_shares.csv` |
| `figures/` | every figure the notebook shows |

`checkpoints/` holds the best checkpoint of every run during the session. Only the selected one is copied into `evidence/`.

## Inference on a new image

After a run, or after unpacking `evidence_bundle.zip` next to the two modules:

```python
import weightseg as W

device = W.pick_device()
model, card = W.load_model("evidence/selected_model.pt", device)
labels = W.segment_image("photo.jpg", model, card["short_side"], device, save_to="predictions")
```

`labels` is a NumPy array at the original image size with values 0 to 4. With `save_to`, the function writes `photo_labels.png` (the label map) and `photo_overlay.jpg` (the image with the predicted classes tinted and a class legend).
