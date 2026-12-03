# Primer: hearts, MRI and U-Nets in 10 minutes

You don't need any biology or deep learning background for this case study. This page covers everything the notebook assumes you know.

## 1. The heart part

The heart has four chambers. The one that matters here is the **left ventricle (LV)**: the main pumping chamber, which pushes blood out to the whole body. In a cross-section it looks like a **ring**:

- **Myocardium:** the ring itself, the heart muscle that does the squeezing.
- **Blood pool:** the blood inside the ring.

Every heartbeat has two key moments:

- **End-diastole (ED):** the heart is fully relaxed and full of blood. The ring is big.
- **End-systole (ES):** the heart has just squeezed. The blood pool is small and the muscle looks thicker.

Researchers compare those two moments to measure how well a heart pumps. The most common measure is **ejection fraction (EF)**, the share of the blood that gets pushed out each beat:

> EF = (blood volume at ED − blood volume at ES) ÷ blood volume at ED

A healthy mouse heart pushes out roughly half to two-thirds of its blood. A failing heart pushes out much less.

## 2. The MRI part

MRI takes pictures inside the body without surgery or radiation. For the heart, the scanner takes:

- **Slices:** thin cross-sections from the top (base) of the heart to the tip (apex), like slicing a loaf of bread. Our mice have 8–11 slices each.
- **Frames:** a short movie of one heartbeat at each slice, which is why this is called *cine* MRI. Our mice have 17–36 frames.

So each mouse is a 4D array: height × width × slices × frames.

To measure EF, someone traces the myocardium and blood pool on every slice at ED and at ES. That tracing, called **segmentation**, is the slow, manual step this case study tries to automate.

## 3. The deep learning part

**Segmentation** means giving every pixel a label. Here there are three: background, myocardium and blood pool. A segmentation model takes an image in and returns a label map the same size out.

A **U-Net** is the classic model for this job. It has two halves, drawn as a "U":

- **Encoder (going down):** shrinks the image step by step, learning *what* is in it ("that's a heart").
- **Decoder (going up):** grows it back to full size, working out *where* each thing is.
- **Skip connections (across):** at each level, the decoder gets a copy of the encoder's detailed, full-resolution features, so edges stay sharp.

The published model in this case study, **UNet 3+**, adds more skip connections between every level, plus extra outputs at each level during training. The question is whether that extra complexity is worth it.

## 4. The scoring part: Dice

How do you grade a tracing? Pixel accuracy is misleading: about 98% of each image is background, so a model that predicts "no heart" everywhere would score 98%.

Instead we use the **Dice score**, which only looks at the structure you care about:

> Dice = 2 × (pixels both the model and the expert marked) ÷ (pixels the model marked + pixels the expert marked)

- **1.0:** the model's tracing matches the expert's exactly.
- **0.0:** no overlap at all.
- **Around 0.9:** very good. The tracings differ by roughly a pixel at the edges.

**Example:** the expert marks 100 pixels as myocardium. The model marks 90, and 80 of those are right. Dice = 2 × 80 ÷ (100 + 90) = **0.84**.

We score the myocardium and blood pool separately, at ED and at ES, so we can see where the model struggles, not just how it does on average.

## 5. Splitting by mouse

Slices from the same heart look almost identical. If some slices of a mouse land in training and others in test, the model has already "seen" that heart, and the test score will look better than it really is. This is called **data leakage**. We avoid it by putting whole mice into training, validation or test.

## Where to go next

- **Blog explainer:** Premanand S, "A comprehensive guide to UNET architecture," *Analytics Vidhya*, 2023, which covers U-Nets in more depth, with Keras code.
- **Research article:** Fernández-Llaneza et al., *Scientific Reports*, 2022, which shows U-Nets tracing rat hearts and turns the tracings into ejection fraction.
- **The dataset paper:** Shah et al., *J. Cardiovasc. Magn. Reson.*, 2026, which describes the data and the UNet 3+ benchmark you'll compare against.
