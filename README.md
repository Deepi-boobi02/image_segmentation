# Does the order of training images matter? Curriculum learning against random order for five-class segmentation

This repository holds one Colab notebook, `Deepika-curriculum-order.ipynb`, that labels every pixel of an image as background, person, car, chair or clock, and asks whether the order in which training images are shown changes how fast and how well the model learns.

## The question and the three arms

A short probe model (2 epochs, seed 4500, trained on the training split only) gives every training image a difficulty score: its weighted cross-entropy loss in float32. The scores order the training images from easiest to hardest. Three arms then train the same model on the same data for the same number of updates; only the order differs.

| Arm | What the training pool holds in each epoch | Seeds |
|---|---|---|
| random order | all training images, reshuffled every epoch | 4501, 4502, 4503 |
| easy-to-hard (curriculum) | the easiest 40% of images at the start, growing linearly to all images by the half-way epoch, then all images in random order | 4501, 4502, 4503 |
| hard-to-easy (anti-curriculum) | the same schedule started from the hardest end | 4501, 4502, 4503 |

Every epoch has the same number of updates in every arm. When the pool is smaller than an epoch, it is reshuffled and tiled. Clock images in the pool are drawn twice, and rare-class crop anchoring is used, in the same way in all three arms.

The hypothesis clauses and the result that would count against each one are listed at the top of the notebook. Each clause gets exactly one printed decision line in day 12.

## Model and training recipe

- Encoder: torchvision ShuffleNetV2 x1.0 with ImageNet weights. Its BatchNorm layers are frozen (statistics and affine weights), and it learns at 0.1 times the decoder learning rate.
- Decoder: a small feature pyramid. Each level gets a 1x1 lateral convolution, levels are joined by top-down addition, and a 3x3 head with GroupNorm and ReLU6 feeds a 1x1 classifier. Input side 320.
- Optimiser: SGD with Nesterov momentum 0.9, decoder rate 0.02 and weight decay 0.0001. The rate warms up linearly over 300 updates and is divided by 5 at 60% and at 85% of the updates. There is no gradient clipping.
- Loss: cross-entropy with class weights. Each weight is the inverse fourth root of the class's share of training pixels, normalised to mean 1 and capped at 3. Crop anchoring on the rarest class present is also used.
- Precision: on CUDA the forward pass during training uses mixed precision, but the loss is always computed on float32 logits outside autocast. Validation and test scoring, the reload check, the Gemini images and the helper function all run in float32.
- Evaluation keeps the aspect ratio. The shorter side is resized to 320, the image is padded to a multiple of 32, and the padding is cropped away. The logits are then resized back to the original size, and scores are taken at the original size. Crowd regions are ignored (label 255).
- Selection: within each run, I keep the checkpoint with the best validation fg4 from 60% of training onwards. This uses the same rule in every arm and only the validation split. Each run is scored once on the test split. The deployed model is the run with the highest validation fg4.

## Data placement

Put `RMDS_segmentation_dataset_semA_2026.zip` next to the notebook or in `/content`. An already extracted folder with `annotations.json` and `images/` also works. Put the ten Gemini images in `gemini/` (with `gemini/prompts.txt`), or put `Gemini-images.zip` in the same place. On Colab the first step opens an upload box for anything it cannot find. If the Gemini images are still missing, that section prints a skip message and the run still finishes.

## Running on Colab

1. Open the notebook in Google Colab and choose Runtime, Change runtime type, T4 GPU.
2. Upload the dataset zip and `Gemini-images.zip` to `/content`, or upload them when asked.
3. Leave `start_clean = yes` in the settings cell and choose Runtime, Run all.
4. Read the day 8 projection. If it is above 115 minutes, lower `epochs` in the settings text and run all again.
5. If the session disconnects, set `start_clean = no` and run all again. Finished runs and the probe are reused, matched by a hash of the settings, the split manifest, the difficulty scores, the arm and the seed.
6. The last step downloads `deepika_curriculum.zip`. Also download the executed notebook.

Any setting can be replaced by an environment variable named `DG_` plus the key in capitals, for example `DG_EPOCHS=20` or `DG_WORKERS=0`.

## Run order

| Step | What it does |
|---|---|
| day01_collect | finds the dataset and the Gemini images, with upload boxes on Colab |
| day02_decode | decodes polygons and both RLE forms at original size, applies the overlap rule and maps crowd regions to 255 |
| day03_twins | near-duplicate screen: a 10x10 mean hash, then the colour-thumbnail difference |
| day04_partition | 70/15/15 split by image groups across 100 seeded candidate draws, with the split manifest and its hash |
| day05_inspect | training-split EDA: pixel shares, loss weights, object sizes, co-occurrence, aspect ratios |
| day06_toolkit | metrics (IoU, Dice, precision, recall, fg4, fg3), checked against a hand-worked example |
| day07_network | model, crop feed and training step |
| day08_stopwatch | timing pilot and projection against 115 minutes |
| day09_probe | probe model and difficulty scores (training split only) |
| day10_pools | per-epoch pools for each arm and the clock share in each pool |
| day11_train | three arms x three seeds, with validation every epoch and clock pixel counts |
| day12_judge | test scores, per-class tables, bootstrap, difficulty against final IoU, hypothesis decisions |
| day13_reference | pretrained SegFormer (ADE20K) on the same test images |
| day14_outside | reload check, helper function and Gemini images |
| day15_parcel | Diary and evidence zip |

## Runtime

The submitted run used a Colab NVIDIA L4 GPU (two short preflight runs had been done on a T4 beforehand). Day 8 projected 33.2 minutes for the whole run on the L4, the nine training runs took 26.8 minutes in total, and day 15 reported 28.18 minutes for the full run with 3.74 GB of memory in use. `deepika_curriculum.zip` holds 56 files in 9.29 MB, with only the deployed checkpoint `random_4503.pt` inside.

## Results of the submitted run

All nine runs finished and none aborted. The split kept draw 95 (seed 4685, hash 3bc33b335428) with 490, 105 and 105 images and 34, 7 and 7 clock images; one test image holds 66.3631% of the test clock pixels, so test clock IoU leans heavily on it.

Test split, mean over 3 seeds (sample SD in brackets):

| Arm | fg4 | fg3 | clock | val fg4 |
| --- | --- | --- | --- | --- |
| random order | 0.4204 (0.0098) | 0.4079 (0.0111) | 0.4579 (0.0062) | 0.3734 (0.0064) |
| easy-to-hard | 0.4050 (0.0134) | 0.4126 (0.0061) | 0.3824 (0.0518) | 0.3705 (0.0046) |
| hard-to-easy | 0.4153 (0.0034) | 0.4033 (0.0036) | 0.4510 (0.0062) | 0.3699 (0.0038) |

The paired bootstrap resamples the 105 test images, not seeds (2000 replicates). Easy-to-hard minus random: fg4 -0.0150 (95% interval -0.0305 to 0.0087), fg3 0.0046 (-0.0091 to 0.0145), clock -0.0740 (-0.1216 to 0.0000). Hard-to-easy minus random: fg4 -0.0051 (-0.0156 to 0.0064), fg3 -0.0045 (-0.0178 to 0.0085), clock -0.0068 (-0.0260 to 0.0125). Every fg4 and fg3 interval includes zero, so no training order wins on the test split.

- H1 NOT SUPPORTED: easy-to-hard needed 469.3 updates on average to reach validation fg4 0.25 (440, 440 and 528), against 308.0 for random (308 in every seed). The curriculum was slower.
- H2 NOT SUPPORTED: the widest gap between arm means on test fg4 is 0.0154, above the pooled seed SD of 0.0098.
- H3 NOT SUPPORTED: random order has the highest test clock IoU, and clock images are not hard for the probe (median clock image percentile 38.4, against the 60 needed).
- H4 SUPPORTED: the printed "curriculum effect" is the easy-to-hard validation fg4 minus the random validation fg4, averaged over epochs. It is -0.0275 over epochs 1 to 18 and -0.0039 over the last 3 epochs. The code compares the sizes of these two numbers, so the effect is larger early, but it is negative: the curriculum trailed random early and caught up by the end.

Easy-to-hard first predicted a correct clock pixel on validation at epochs 9, 10 and 12, against epochs 5 to 8 for random and 3 to 6 for hard-to-easy. This is not because its first pool lacked clock images: the easy-to-hard pool at epoch 1 holds 9.1837% clock images, more than random (6.9388%) and hard-to-easy (5.1020%). The arm was slower on every class: it predicted no chair pixel on validation before epoch 10 in any seed, and its training loss at epoch 2 was about 0.30 against about 0.80 for random, so the easiest images gave little to learn from. Its lower and more variable test clock IoU comes from two seeds going opposite ways: seed 4501 predicted 19105 test clock pixels (12530 correct) and seed 4503 only 10209 (8681 correct).

The probe does not predict what stays hard in the usual direction: the Spearman rho between probe difficulty and final per-image training IoU is positive (0.3175 random, 0.2850 easy-to-hard, 0.3658 hard-to-easy), and the easiest quarter ends with the lowest mean IoU (0.3023 for random against 0.5520 for the hardest quarter).

The deployed model is random order seed 4503 (validation fg4 0.3775, test fg4 0.4130, fg3 0.4000). The pretrained SegFormer-b1 reference reaches test fg4 0.5609 and fg3 0.5930, but it was trained on ADE20K, which overlaps this dataset, and it resizes every image to 512x512, so the comparison is not like for like.

Gemini images (deployed model): the clocks in 02, 03, 06 and 08.png are labelled clock; 5421 clock pixels in 01.png sit on the car wheels; the large brass clock in 09.png gets 0 clock pixels; the cartoon boy in 03.png gets 0 person pixels; and no clock can be seen on the tower in 05.png, where 0 clock pixels are predicted. Foreground is largest in 06.png (21.9727%) and smallest in 05.png (4.5791%).

## What the run writes

The folder `deepika_curriculum/` holds:

- `figures/`: every figure, which is also shown inline
- `tables/`: the split manifest, difficulty scores, pools, decisions, Diary and the settings used
- `confusions/`: per-image 5x5 confusion counts as `.npz` for validation and test, one file per run plus the reference model
- `runs/`: run records and reload references
- `checkpoints/`: float32 weights for each run
- `maps/`: class-id label maps of the Gemini images

`deepika_curriculum.zip` packs all of this. It includes only the deployed checkpoint.

## Segmenting a new image

After day 14 has run, call:

```python
label_map = segment_any("my_photo.jpg")
```

This returns a uint8 array with the original height and width, holding 0 background, 1 person, 2 car, 3 chair and 4 clock. The function also accepts a PIL image or an RGB array, and it runs in float32.

## Reproducibility

The settings text, the split seed (4590) and the arm seeds fix the split, the crops and the start weights. The split manifest hash is printed in day 4. Package versions are in `requirements.txt`. Mixed precision and cuDNN kernels on the GPU are not bit-exact from one session to the next, so a rerun can differ slightly. The reload check prints how many pixels differ between the reloaded checkpoint and the in-memory model.
