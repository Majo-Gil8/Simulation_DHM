# Simulation_DHM
 
Synthetic data generation pipeline for **Digital Holographic Microscopy (DHM)** of micro-composite particles.  
This repository produces labeled, ground-truth video datasets intended for benchmarking particle tracking and hologram reconstruction algorithms.

---

## Overview
 
The pipeline has two sequential stages:
 
```
Stage 1 – Particle simulation
   Generates synthetic microscopy frames of moving particles
   (controlled size, speed, and contrast)
         ↓
Stage 2 – DHM hologram simulation
   Converts each frame into an off-axis DHM hologram
   (optional speckle noise and defocus)
```
 
Each stage is self-contained, interactive, and prompts the user for all relevant parameters at runtime — no manual editing of the source code is required.
 
---
 
## Repository Structure
 
```
Simulation_DHM/
│
├── Simulation_frames/
│   └── micro-composites_simulation.py   # Stage 1 – particle motion simulator
│
├── Simulation_holograms/
│   ├── DHM_Main.py       # Stage 2 – hologram generator (main script)
│   ├── DHM_simulation.py             # Core optical simulation functions
│   ├── utilities.py                     # Image I/O, Fourier helpers, masks
│   ├── reference_wave.py                # Digital reference wave computation
│   ├── filter_hologram.py               # +1 order spatial filtering
│   └── minimization_compensation.py     # Phase compensation cost function
│
└── Videos/
    └── *.avi                            # Example output videos
```
 
---

## Requirements
 
Install all dependencies with:
 
```bash
pip install numpy pandas matplotlib imageio[ffmpeg] opencv-python scipy scikit-image Pillow
```
 
| Package | Purpose |
|---------|---------|
| `numpy` | Numerical arrays and FFT operations |
| `pandas` | CSV trajectory export |
| `matplotlib` | Frame rendering and plots |
| `imageio[ffmpeg]` | Video compilation (AVI) |
| `opencv-python` | Image I/O and phase normalization |
| `scipy` | Gaussian filters, optimization |
| `scikit-image` | Image quality metrics (MSE, SSIM) |
| `Pillow` | Auxiliary image handling |
 
> Python 3.9 or higher is recommended.
 
---
 
## Stage 1 — Particle Motion Simulation
 
**Script:** `Simulation_frames/micro-composites_simulation.py`
 
Simulates the 2D Brownian-like motion of spherical particles in a microscopy field of view. On each run, the script asks:
 
```
Number of particles: 
Same diameter for all particles? [y/n]
  → if n: Min / Max diameter [µm]  (linear distribution)
Same speed for all particles? [y/n]
  → if n: Min / Max speed [µm/s]  (random uniform draw per particle)
Particle contrast level? [1/2/3]
  1 – Low    (similar gray levels, realistic for DHM)
  2 – Medium (moderate contrast)   ← recommended default
  3 – High   (black background, white particles)
```
 
### Optical model
 
| Parameter | Value |
|-----------|-------|
| Sensor pixel size | 3.75 µm/pixel |
| Objective magnification | 40× |
| Effective pixel size (object plane) | 0.09375 µm/pixel |
| Field of view | 95.7 µm × 95.7 µm |
| Frame rate | 15 fps |
| Total duration | 30 s (450 frames) |
 
### Outputs
 
The script creates a folder named automatically from the chosen parameters (e.g. `sim_N10_Du_Sr/`):
 
| File | Description |
|------|-------------|
| `frame_000.png` … `frame_NNN.png` | Individual simulation frames |
| `random_walk_particles.avi` | Compiled video |
| `trajectories.png` | Particle paths in pixel coordinates |
| `trajectories_um.png` | Particle paths in micrometer coordinates |
| `speeds_instantaneous_um_s.png` | Instantaneous speed vs time |
| `trajectories_quiver_um.png` | Velocity vector field |
| `trajectories_px.csv` | Position data in pixels |
| `trajectories_um.csv` | Position data in micrometers with timestamps |
| `speed_summary_means.csv` | Mean speed per particle |
 
---

## Stage 2 — DHM Hologram Simulation
 
**Script:** `Simulation_holograms/DHM_Main.py`
 
Takes the frames generated in Stage 1 and converts each one into a synthetic off-axis DHM hologram. On each run, the script asks:
 
```
Path to the particle simulation folder:
Add speckle noise? [y/n]
  → if y: Speckle amplitude std  (recommended: 0.1 – 0.4)
          Speckle phase std      (recommended: 0.1 – 0.5)
Simulate defocus? [y/n]
  → if y: Same defocus for all frames? [y/n]
            if y: Defocus distance z [µm]
            if n: Min / Max defocus z [µm]  (random draw per frame)
```
 
### Optical model
 
| Parameter | Value |
|-----------|-------|
| Light source | HeNe laser, λ = 0.633 µm |
| Sensor pixel pitch | 3.75 µm/pixel |
| Objective magnification | 40× |
| Numerical aperture | 0.65 |
| Tube lens focal length | 200 000 µm |
| Configuration | Off-axis |
 
### Hologram formation pipeline (per frame)
 
1. Read grayscale frame and rescale histogram
2. Add structured background noise (always, low level)
3. *(optional)* Add speckle noise — amplitude and phase independently
4. Propagate object wave through the imaging system (objective + tube lens)
5. *(optional)* Apply defocus via **Angular Spectrum** propagation at distance z
6. Generate off-axis reference wave
7. Compute hologram = |object wave + reference wave|²
8. Save as PNG
### Defocus modes
 
| Mode | Description |
|------|-------------|
| Fixed | All frames use the same z. Models a misaligned microscope. |
| Variable | Each frame gets a random z from [z_min, z_max]. Models particles moving in depth (Z axis). |
 
> Positive z: particle beyond the focal plane. Negative z: before the focal plane.  
> Typical range for this optical setup: ±100 – ±5000 µm.
 
### Outputs
 
A subfolder is created inside the input folder, named after the chosen options (e.g. `holograms_speckle_defocus_variable/`):
 
| File | Description |
|------|-------------|
| `hologram_000.png` … `hologram_NNN.png` | Synthetic DHM holograms |
| `simulation_params.txt` | Full parameter log for reproducibility |
| `defocus_log.csv` | Per-frame z values *(variable defocus mode only)* |
 
---

## Example Results
 
Example output videos are provided in the `Videos/` folder. Each video corresponds to a different parameter configuration, with the filename encoding the key settings.
 
