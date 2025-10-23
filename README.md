# HarmoniaGAN: Chord‑Conditioned Melody Generation in PyTorch

Generate monophonic melodies conditioned on chord progressions using a GAN with feature matching and music‑theory‑inspired penalties. The project includes end‑to‑end data preparation, training, sampling, and a simple harmony analysis metric.

## What’s inside

- Chord‑conditioned Generator and Discriminator (PyTorch)
- Previous‑bar conditioning (temporal context)
- Feature matching (stabilizes GAN training)
- Adaptive loss weighting between GAN/FM/penalty terms
- Music‑theory‑inspired penalties for better musicality:
  - Sparsity penalty (discourages the same note for all timesteps)
  - Unique‑notes penalty (encourages note variety in a bar)
  - Distribution penalty via entropy (avoids skewed pitch use)
- Harmony analysis utility to measure alignment with chord scales
- Reproducible training and sampling workflow in notebooks

## Repository structure

- `model.py` — PyTorch models:
  - `generator`, `discriminator`: training models
  - `sample_generator`: sampling model with single‑note selection
  - `MultitrackGenerator`, `MultitrackDiscriminator` (experimental)
- `ops.py` — Helper ops: BN wrappers, concat utilities, losses (BCE w/ logits, L2), activations
- `training.ipynb` — End‑to‑end pipeline: data load/split, training loop with checkpoints, loss plots, sampling, harmony analysis
- `preprocessing.ipynb` — (Optional) extra preprocessing explorations

Artifacts (created at runtime):
- `augmented_matrices/` — expected input folder with per‑song `.npy` files (see Data format)
- `models/` — model checkpoints (e.g., `checkpoint_epoch_*.pth`, `netG_epoch_*.pth`)
- `savedlosses/` — serialized loss curves
- `file/`, `draw/` — example image dumps and loss plots
- `output/` — generated samples (`output_songs.npy`, `output_chords.npy`)

## Data format and expectations

Place input files under `augmented_matrices/` in the project root. The notebook auto‑detects them based on file suffixes:

- Melody files: `{song}_melody.npy`
  - Loaded as a piano‑roll and split into bars of 16 timesteps
  - Saved as `melody.npy` and `melody_prev.npy` (current and previous bars)
- Chord files: `{song}_chords.npy`
  - One‑hot 13‑dimensional vector per bar: 12 roots + 1 minor flag
  - Saved as `chords.npy`

Notes/pitches: C4 (60) to B5 (83); 84 reserved for silence. Bars are 16 timesteps wide.

## Model summary (training path)

- Inputs to `generator` per bar:
  - Noise `z` (100‑dim)
  - Previous bar `prev_x` (1×16×128 piano‑roll)
  - Chord vector `y` (13‑dim)
- Output: next bar (1×16×128), sigmoid‑activated
- Losses:
  - GAN loss (BCE with logits)
  - Feature matching losses (feature maps + mean image)
  - Penalties: sparsity, unique notes, entropy (distribution)
  - Adaptive weighting to balance terms dynamically

`sample_generator` produces single‑note per timestep by taking argmax over pitches (binary selection).

## Getting started

1) Environment
- Python 3.8+
- Install dependencies (see `requirements.txt`)

2) Data
- Create `augmented_matrices/` in the repo root
- Add your per‑song files named `{song}_melody.npy` and `{song}_chords.npy`

3) Train
- Open `training.ipynb`
- Run cells in order:
  - Loads and prepares `melody.npy`, `melody_prev.npy`, `chords.npy`
  - Splits into train/test
  - Trains GAN (`models/` + `savedlosses/` are populated)
  - Optionally draws loss curves to `draw/`

4) Sample
- At the end of the notebook, load `netG` and generate bars conditioned on test chords
- Generated arrays are saved under `output/`

5) Harmony analysis
- Run the last cell: `analyze_harmonic_alignment('output')`
- Prints the percentage of notes aligned to the implied chord scales

## Minimal install

You can use either the requirements file or install manually.

- With requirements: `pip install -r requirements.txt`
- Core packages: `torch`, `torchvision`, `numpy`, `matplotlib`, `tqdm`, `ipdb`

Note: For PyTorch on Windows, follow the official site to pick the correct wheel for your CUDA/CPU configuration.

## Notes and tips

- Paths: The notebook sets `PROJ_PATH = <repo_root>/augmented_matrices`. Keep your data there.
- Checkpoints: By default, checkpoints save every 5 epochs to `models/` and final weights by epoch.
- GPU memory: The notebook includes memory cleanup utilities between epochs. Adjust batch size if you hit OOM.
- Velocity training: If you later add velocity to the piano‑roll, there are commented hints in the training loop on what to change.

## Roadmap / ideas

- Add small demo dataset and quickstart
- Export MIDI from generated piano‑rolls
- Expand to polyphonic melody or multitrack generation
- Add evaluation metrics beyond scale alignment (e.g., tonal tension, pitch class histograms)

## License

No license specified. Add a license file if you plan to share or build upon this work.