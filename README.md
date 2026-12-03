# Heart of the Matter: Tracing a Mouse Heart with Deep Learning

*A DS 4002 case study for second-year students · University of Virginia*

[![Open the starter notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/haero-lee/DS4002-CS3-Mouse-Heart-Segmentation/blob/main/SCRIPTS/heart_seg_starter.ipynb)

Heart researchers study mice with MRI, and every scan has to be traced by hand: someone outlines the heart's main pumping chamber, slice by slice, to measure how well it pumps. In this case study you train a neural network to do that tracing, test it on mice it has never seen, compare it with a published model, and tell a (fictional) lab director whether they can trust it.

No background in MRI or deep learning is needed. The starter notebook runs on free Google Colab.

## Start here

1. Read the **[Hook](Hook.pdf)**, your one-page mission briefing.
2. Read the **[Rubric](Rubric.pdf)**: the steps and exactly what you need to hand in.
3. Read the **[primer](SUPPLEMENTAL_MATERIALS/primer.md)**: the heart, MRI and U-Nets in plain language (10 minutes).
4. Open the **starter notebook** with the Colab button above, turn on the GPU (*Runtime → Change runtime type → T4 GPU*), and run it.

## What's in this repository

```text
DS4002-CS3-Mouse-Heart-Segmentation/
├── README.md                       This file
├── Hook.pdf                        One-page mission briefing
├── Rubric.pdf                      Task, steps and grading criteria
├── LICENSE                         MIT license for the code and documents in this repo
├── requirements.txt                Python packages (only needed outside Colab)
├── DATA/
│   ├── README.md                   How to download the MRI data, plus a data dictionary
│   └── benchmark_unet3plus.csv     Published scores to compare your model against
├── SCRIPTS/
│   ├── heart_seg_starter.ipynb     Starter notebook: explore, split, train, evaluate, compare
│   └── heart_seg_utils.py          Helper functions the notebook imports (loading, U-Net, Dice, plots)
└── SUPPLEMENTAL_MATERIALS/
    ├── README.md                   The two readings to print, with links
    ├── primer.md                   Plain-language background for the case study
    ├── example_output.png          What a finished model's tracing looks like
    └── document_sources/           Editable HTML sources for the Hook and Rubric
```

## The data

The case study uses an open dataset of cine short-axis cardiac MRI from **130 mice**, released by Shah et al. [1] under the GPL-3.0 license. It is about 3.5 GB, too large for this repo, so the notebook downloads it for you. To download it yourself, see [DATA/README.md](DATA/README.md).

## Running outside Colab

You need Python 3.10+ and, ideally, an NVIDIA GPU.

```bash
git clone https://github.com/haero-lee/DS4002-CS3-Mouse-Heart-Segmentation.git
cd DS4002-CS3-Mouse-Heart-Segmentation
pip install -r requirements.txt
jupyter notebook SCRIPTS/heart_seg_starter.ipynb
```

Set `QUICK_TEST = True` in the first code cell to check that everything runs in a couple of minutes before you train for real.

## References

The first two readings below are the ones to print for the hard copy (see [SUPPLEMENTAL_MATERIALS](SUPPLEMENTAL_MATERIALS/README.md)).

1. W. Shah et al., "Open-source pre-clinical image segmentation: mouse cardiac magnetic resonance imaging datasets with a deep learning segmentation framework," *J. Cardiovasc. Magn. Reson.*, vol. 28, no. 1, Art. no. 102706, 2026, doi: [10.1016/j.jocmr.2026.102706](https://doi.org/10.1016/j.jocmr.2026.102706).
2. Premanand S, "A comprehensive guide to UNET architecture," *Analytics Vidhya*, Aug. 1, 2023. [Online]. Available: https://www.analyticsvidhya.com/blog/2023/08/unet-architecture-mastering-image-segmentation/
3. D. Fernández-Llaneza et al., "Towards fully automated segmentation of rat cardiac MRI by leveraging deep learning frameworks," *Sci. Rep.*, vol. 12, Art. no. 9193, 2022, doi: [10.1038/s41598-022-12378-z](https://doi.org/10.1038/s41598-022-12378-z).
4. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc. MICCAI*, 2015, pp. 234–241, doi: [10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28).
5. H. Huang et al., "UNet 3+: A full-scale connected UNet for medical image segmentation," in *Proc. IEEE ICASSP*, 2020, pp. 1055–1059.
6. mrphys, "Open-Source_Pre-Clinical_Segmentation," GitHub. [Online]. Available: https://github.com/mrphys/Open-Source_Pre-Clinical_Segmentation
7. H. Lee, A. Nguyen, and H. Aytoda, "DS4002-Project3," GitHub, 2026. [Online]. Available: https://github.com/haero-lee/DS4002-Project3 (the original project this case study is based on)

## Acknowledgements

This case study is based on Project 3 of DS 4002 (Team Dataverse: Haero Lee, Andrew Nguyen and Hershi Aytoda). Thanks to Shah et al. for openly sharing their data and code, and to Prof. Loreto Alonzi and the DS 4002 teaching team. The rubric format follows the DS 4002 rubrics, adapted from Streifer & Palmer (2020).
