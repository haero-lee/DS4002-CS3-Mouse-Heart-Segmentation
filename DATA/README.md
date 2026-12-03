# Data

## Where the data comes from

The MRI data was collected and expertly traced by Shah et al. at University College London and released openly with their paper [1] in the GitHub repository [mrphys/Open-Source_Pre-Clinical_Segmentation](https://github.com/mrphys/Open-Source_Pre-Clinical_Segmentation), under the **GNU GPL-3.0** license. These are existing animal-research images: no new experiments were done for this case study, and there is no human data.

At about 3.5 GB, the dataset is too large to store here.

## How to get it

**In Google Colab:** do nothing. Part 0 of the starter notebook downloads it.

**On your own computer**, from the top level of this repository:

```bash
git clone --depth 1 https://github.com/mrphys/Open-Source_Pre-Clinical_Segmentation.git mrphys
mv mrphys/Data WBH5Data
ls WBH5Data | wc -l      # should print 130
```

The notebook expects the files in a folder called `WBH5Data`; change `DATA_DIR` in its first code cell if you put them elsewhere. `.gitignore` keeps this folder out of Git.

## Data dictionary

There is one HDF5 file per mouse, from `Mouse1.h5` to `Mouse130.h5`. Read them in Python with `h5py`, or with `heart_seg_utils.load_mouse()`.

| Field | Shape / type | What it means |
|---|---|---|
| `Images` | 256 × 256 × slices × frames, numbers | The MRI. Each mouse has 8–11 **slices** (cross-sections from the base of the heart to the tip) and 17–36 **frames** (moments in one heartbeat). Brightness values have no fixed unit and vary between scans. |
| `Masks` | same shape as `Images`, integers | The expert's tracing: **0** background, **1** myocardium (heart muscle), **2** blood pool (blood inside the left ventricle). Frames the expert didn't trace are all zeros. |
| `Frames_with_ROI` | list of integers | The frames the expert traced: end-diastole (relaxed), end-systole (squeezed), and a few extra frames in some mice. |

Useful numbers:
- About 2,800 traced 2D images across the 130 mice.
- Background makes up about 98% of the pixels in a traced image, so the heart is a small target.

## Benchmark file

`benchmark_unet3plus.csv` holds the published test scores of the UNet 3+ model from Table 1 of Shah et al. [1]: Dice (mean and standard deviation) across 25 test mice, for each structure at end-diastole (ED) and end-systole (ES). These are the numbers you compare your model against. They were copied from the paper, not computed here.

## Reference

[1] W. Shah et al., "Open-source pre-clinical image segmentation: mouse cardiac magnetic resonance imaging datasets with a deep learning segmentation framework," *J. Cardiovasc. Magn. Reson.*, vol. 28, no. 1, Art. no. 102706, 2026, doi: 10.1016/j.jocmr.2026.102706.
