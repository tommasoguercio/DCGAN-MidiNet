# DCGAN-MidiNet: Enhancing Expressiveness in Symbolic Music Generation

This project explores **generalizations of the DCGAN-based MidiNet architecture** for symbolic-domain music generation, introducing **pauses, velocity modeling, and music-theory-inspired penalties** to improve expressiveness, phrasing, and harmonic coherence.
The model generates **chord-conditioned monophonic melodies** with feature matching, previous-bar conditioning, and adaptive loss weighting.

> **Authors:** Aurora Costantini, Rodrigo Golan, Tommaso Guercio
> *Department of Physics, University of Padova*

---

## Overview

Generative Adversarial Networks (GANs) have shown remarkable potential for **symbolic music generation**, yet they often struggle with repetitive patterns, static phrasing, and limited expressiveness.
Building upon **MidiNet** (Yang et al., 2017), this project introduces several architectural and training generalizations to address those challenges.

Our main contributions:

1. **Pauses model** — Introduces explicit rests between notes for more natural phrasing.
2. **Velocity model (VMod)** — Incorporates MIDI velocity for expressive dynamics.
3. **Adaptive loss weighting** — Dynamically balances GAN, feature-matching, and penalty terms.
4. **Music-theory-inspired penalties** — Reduce excessive repetition and enforce pitch diversity.
5. **Improved preprocessing** — Extracts clean 8-bar segments with chord-melody alignment and silence markers.

---

## Model Architecture

The model builds upon the **DCGAN** framework, incorporating **dual conditioning**:

* **1-D chord condition:** guides harmonic progression.
* **2-D previous-bar condition:** enforces temporal coherence.

Training employs **feature matching** and additional penalties to encourage variety and natural phrasing.

### General architecture

![Fig. 1: General structure of the network](images/general_diagram.png)


### Detailed architecture diagram

![Fig. 3a: Detailed diagram of the model for symbolic-domain music generation](images/generator_diagram.png)

---

![Fig. 3b: Detailed diagram of the model for symbolic-domain music generation](images/discriminator_diagram.png)

---

## Data Processing Pipeline

The preprocessing stage prepares MIDI data from the **Lakh MIDI Dataset** into a structured format suitable for chord-conditioned training.

1. **Time signature filtering** – keeps only 4/4 pieces.
2. **Melody & chord extraction** – identifies melody/chord tracks and 8-bar segments.
3. **Matrix conversion** – converts segments to piano-rolls (`128×128`) with binary note activations.
4. **Pitch normalization** – transposes melodies into the C4–B5 range.
5. **Silence encoding** – adds an explicit “pause” row.
6. **Velocity handling (for VMod)** – replaces binary activations with normalized velocity values.

Example of a generated piano-roll:

![Fig. 2: Comparison between a real test melody and a generated sequence](images/piano_roll.png)

---

## Model Variants

### Pauses Model

Introduces silence encoding and **repetition / entropy penalties**:

* Prevents overuse of a single pitch.
* Encourages a balanced note distribution.
* Promotes phrasing similar to natural music.

### Velocity Model (VMod)

Adds **velocity conditioning** for expressive output.
Modifies loss functions to handle continuous note intensities while maintaining pitch coherence.

---

## Results

Qualitative and quantitative evaluations demonstrate:

* **Improved phrasing** and melodic diversity with the pauses model.
* **Realistic dynamics** in velocity-conditioned outputs.
* **Harmonic coherence >99%**, measured as the percentage of notes aligning with the chord scale.

Generated examples are available in the `midi_examples/` directory:

* `pauses_model.mid`
* `VMod.mid`

---

## Repository Structure

* `model.py` — PyTorch architectures for Generator, Discriminator, and Conditioner CNN
* `ops.py` — Helper operations (batch norm, concatenations, losses)
* `training.ipynb` — End-to-end pipeline: preprocessing, training, checkpoints, harmony analysis
* `preprocessing.ipynb` — Dataset preparation and MIDI parsing
* `midi_examples/` — Generated MIDI outputs

---

## Training Summary

* **Input:** noise vector (100-D), chord vector (13-D), previous bar (1×16×128)
* **Losses:**

  * GAN loss (BCE)
  * Feature matching (L2 over feature maps + mean image)
  * Sparsity, uniqueness, and entropy penalties
* **Optimizer:** Adam (`lr=0.0004`)
* **Dataset:** 459 songs → 3672 total bars
* **Epochs:** 30

---

## Credits

This project was developed by:

* **Aurora Costantini**
* **Rodrigo Golan**
* **Tommaso Guercio**

as part of the *Department of Physics, University of Padova*.

---