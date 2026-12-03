# Supplemental materials

## Readings for the hard copy

Print these two and attach them to the right side of the folder.

### 1. Blog explainer: start here

Premanand S, "A comprehensive guide to UNET architecture," *Analytics Vidhya*, Aug. 1, 2023.
https://www.analyticsvidhya.com/blog/2023/08/unet-architecture-mastering-image-segmentation/

**Why read it:** it explains image segmentation and the U-Net (encoder, decoder, skip connections, Dice loss) from the ground up, with TensorFlow/Keras code in the same style as our starter notebook. Read the concept sections closely and skim the code.

*This post is copyrighted by its publisher, so it is linked rather than stored here. To print it, open the link and use your browser's Print → Save as PDF.*

### 2. Technical article: going deeper

D. Fernández-Llaneza et al., "Towards fully automated segmentation of rat cardiac MRI by leveraging deep learning frameworks," *Scientific Reports*, vol. 12, Art. no. 9193, 2022. doi: [10.1038/s41598-022-12378-z](https://doi.org/10.1038/s41598-022-12378-z)
File: `Fernandez-Llaneza_2022_SciRep.pdf` (open access, CC BY 4.0)

**Why read it:** it is the closest published study to this case study: U-Net models tracing rodent hearts in cardiac MRI, compared against expert tracings, then used to compute ejection fraction. It shows how researchers decide whether a model is "good enough," which is the question your memo has to answer. Focus on the introduction, the figures, and the results on Dice and ejection fraction.

## Other files

| File | What it is |
|---|---|
| `primer.md` | Plain-language background: the heart, MRI, U-Nets, Dice, and splitting by mouse |
| `example_output.png` | A finished model's tracing on one test mouse, for reference |
| `document_sources/` | Editable HTML sources for `Hook.pdf` and `Rubric.pdf` (open in a browser and print to PDF) |

## The dataset paper

W. Shah et al., "Open-source pre-clinical image segmentation: mouse cardiac magnetic resonance imaging datasets with a deep learning segmentation framework," *J. Cardiovasc. Magn. Reson.*, vol. 28, no. 1, Art. no. 102706, 2026, doi: [10.1016/j.jocmr.2026.102706](https://doi.org/10.1016/j.jocmr.2026.102706).

This describes the data you are using and the UNet 3+ benchmark. It is useful when you write the "comparison" part of your memo.
