"""
================================================================================
2D PARTICLE MOTION SIMULATION WITH RANDOM WALK DYNAMICS
================================================================================

OVERVIEW:
---------
This script simulates the two-dimensional Brownian motion of multiple spherical
particles suspended in a fluid medium. The simulation generates synthetic video
data and comprehensive trajectory analysis suitable for validating particle
tracking algorithms in microscopy applications.

The script prompts the user interactively to configure:
  - Number of particles
  - Particle diameter(s): uniform or size-distributed (range)
  - Particle speed(s): uniform or speed-distributed (range)

PHYSICAL MODEL:
---------------
- Particles move with constant speed (or individual speeds) in random directions
- Angular deviation increases linearly over simulation time (random walk behavior)
- Boundaries: particles reflect elastically at image borders

OPTICAL PARAMETERS:
-------------------
- Sensor pixel size : 3.75 µm/pixel (typical for scientific cameras)
- Microscope objective: 40× magnification
- Effective pixel size in object plane: 0.09375 µm/pixel
- Field of view: 95.7 µm × 95.7 µm

OUTPUT PRODUCTS:
----------------
Video Output:
  1. random_walk_particles.avi  - Animated video (15 fps, AVI format)

Image Outputs:
  2. trajectories.png           - Particle paths in pixel coordinates
  3. trajectories_um.png        - Particle paths in micrometer coordinates
  4. speeds_instantaneous_um_s.png - Time-series plot of instantaneous speeds
  5. trajectories_quiver_um.png - Velocity vector field overlay on trajectories
  6. frame_000.png … frame_NNN.png - Individual frame images

Data Outputs (CSV):
  7. trajectories_px.csv        - Position data in pixels
  8. trajectories_um.csv        - Position data in micrometers with timestamps
  9. speed_summary_means.csv    - Mean velocity statistics per particle

Authors:        Maria J. Gil, Raul Castaneda
e-mails:        racastaneq@eafit.edu.co
University:     EAFIT-SHOPIA RESEARCH GROUP
Creation date:  2025
Version:        4.0  
"""

# ── Standard imports ─────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter
import imageio
import os
import sys


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – INTERACTIVE PARAMETER CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

def ask_int(prompt, min_val=1, max_val=None):
    """Ask for a positive integer, re-prompt on invalid input."""
    while True:
        raw = input(prompt).strip()
        try:
            val = int(raw)
            if val < min_val:
                print(f"  → Value must be ≥ {min_val}. Try again.")
                continue
            if max_val is not None and val > max_val:
                print(f"  → Value must be ≤ {max_val}. Try again.")
                continue
            return val
        except ValueError:
            print("  → Please enter a valid integer.")


def ask_float(prompt, min_val=0.0, exclusive_min=True):
    """Ask for a positive float, re-prompt on invalid input."""
    while True:
        raw = input(prompt).strip()
        try:
            val = float(raw)
            if exclusive_min and val <= min_val:
                print(f"  → Value must be > {min_val}. Try again.")
                continue
            elif not exclusive_min and val < min_val:
                print(f"  → Value must be ≥ {min_val}. Try again.")
                continue
            return val
        except ValueError:
            print("  → Please enter a valid number (e.g. 2.5).")


def ask_range(prompt_min, prompt_max):
    """Ask for a min/max range, ensuring min < max."""
    while True:
        lo = ask_float(prompt_min)
        hi = ask_float(prompt_max)
        if hi <= lo:
            print("  → Max value must be greater than min value. Try again.")
        else:
            return lo, hi


def ask_yes_no(prompt):
    """Ask a yes/no question, return True for yes."""
    while True:
        raw = input(prompt + " [y/n]: ").strip().lower()
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("  → Please answer 'y' or 'n'.")


# Gray levels for each contrast preset (matplotlib 0–1 float values).
# background color        particle color
_CONTRAST_PRESETS = {
    "1": ((0.40, 0.40, 0.40), (0.50, 0.50, 0.50)),   # Low    – similar grays
    "2": ((0.20, 0.20, 0.20), (0.70, 0.70, 0.70)),   # Medium – noticeable difference
    "3": ((0.00, 0.00, 0.00), (1.00, 1.00, 1.00)),   # High   – black bg / white particles
}
_CONTRAST_LABELS = {
    "1": "Low    (similar gray levels, realistic for DHM)",
    "2": "Medium (moderate contrast)",
    "3": "High   (black background, white particles)",
}


def ask_contrast():
    """Ask the user to choose a contrast preset; return (bg_color, particle_color)."""
    print()
    print("  Particle contrast level:")
    for key, label in _CONTRAST_LABELS.items():
        print(f"    {key} – {label}")
    while True:
        raw = input("  Choose contrast [1/2/3] (default = 2): ").strip()
        if raw == "":
            raw = "2"
        if raw in _CONTRAST_PRESETS:
            return raw, _CONTRAST_PRESETS[raw]
        print("  → Please enter 1, 2 or 3.")


def configure_parameters():
    """
    Interactive terminal wizard that returns a fully populated config dict.
    All physical quantities are in micrometers / seconds.
    """
    print()
    print("=" * 60)
    print("  MICRO-COMPOSITES PARTICLE SIMULATION – SETUP")
    print("=" * 60)

    # ── Number of particles ───────────────────────────────────────────────
    print()
    num_particles = ask_int("Number of particles: ")

    # ── Particle diameters ────────────────────────────────────────────────
    print()
    same_diameter = ask_yes_no("Same diameter for all particles?")

    if same_diameter:
        d = ask_float("  Particle diameter [µm]: ")
        diameters_um = np.full(num_particles, d)
        diameter_mode = "uniform"
        diameter_label = f"{d:.2f} µm"
    else:
        print("  Enter the diameter range (linear distribution across all particles):")
        d_min, d_max = ask_range(
            "    Min diameter [µm]: ",
            "    Max diameter [µm]: "
        )
        diameters_um = np.linspace(d_min, d_max, num_particles)
        diameter_mode = "range"
        diameter_label = f"{d_min:.2f} – {d_max:.2f} µm"

    # ── Particle speeds ───────────────────────────────────────────────────
    print()
    same_speed = ask_yes_no("Same speed for all particles?")

    if same_speed:
        s = ask_float("  Particle speed [µm/s]: ")
        speeds_um_s = np.full(num_particles, s)
        speed_mode = "uniform"
        speed_label = f"{s:.2f} µm/s"
    else:
        print("  Enter the speed range (random uniform draw for each particle):")
        s_min, s_max = ask_range(
            "    Min speed [µm/s]: ",
            "    Max speed [µm/s]: "
        )
        speeds_um_s = np.random.uniform(s_min, s_max, num_particles)
        speed_mode = "range"
        speed_label = f"{s_min:.2f} – {s_max:.2f} µm/s"

    # ── Particle contrast ─────────────────────────────────────────────────
    contrast_key, (bg_color, particle_color) = ask_contrast()
    contrast_label = _CONTRAST_LABELS[contrast_key].split("←")[0].strip()

    # ── Summary ───────────────────────────────────────────────────────────
    print()
    print("-" * 60)
    print("  SIMULATION SUMMARY")
    print(f"  Particles  : {num_particles}")
    print(f"  Diameters  : {diameter_label}  ({diameter_mode})")
    print(f"  Speeds     : {speed_label}  ({speed_mode})")
    print(f"  Contrast   : {contrast_label}")
    print("-" * 60)
    print()

    return {
        "num_particles"   : num_particles,
        "diameters_um"    : diameters_um,
        "speeds_um_s"     : speeds_um_s,
        "diameter_mode"   : diameter_mode,
        "speed_mode"      : speed_mode,
        "diameter_label"  : diameter_label,
        "speed_label"     : speed_label,
        "bg_color"        : bg_color,
        "particle_color"  : particle_color,
        "contrast_label"  : contrast_label,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 – FIXED OPTICAL / ACQUISITION PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

IMAGE_SIZE       = 1024    # pixels (square frame)
DELTA_XY_SENSOR  = 3.75    # µm / pixel  (camera sensor)
MAGNIFICATION    = 40      # microscope objective magnification
FPS              = 15      # frames per second
TOTAL_TIME       = 30      # seconds

# Derived constants
TAM_PIXEL_UM = DELTA_XY_SENSOR / MAGNIFICATION   # effective µm/pixel in object plane
NUM_FRAMES   = FPS * TOTAL_TIME


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 – OUTPUT DIRECTORY
# ══════════════════════════════════════════════════════════════════════════════

def make_output_dir(cfg):
    """Build a descriptive folder name from the simulation parameters."""
    n   = cfg["num_particles"]
    dm  = cfg["diameter_mode"][0]   # 'u' or 'r'
    sm  = cfg["speed_mode"][0]      # 'u' or 'r'
    tag = f"sim_N{n}_D{dm}_S{sm}"
    os.makedirs(tag, exist_ok=True)
    return tag


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 – PARTICLE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════

def init_particles(cfg):
    """
    Initialise particle state dictionaries and trajectory lists.

    Returns
    -------
    particles      : list of dicts  (mutable state per particle)
    trajectories   : list of dicts  (x / y position history)
    initial_positions : list of (x, y) tuples in pixels
    """
    num_particles = cfg["num_particles"]
    diameters_um  = cfg["diameters_um"]
    speeds_um_s   = cfg["speeds_um_s"]

    particles         = []
    trajectories      = [{"x": [], "y": []} for _ in range(num_particles)]
    initial_positions = []

    print(f"\nEffective pixel size : {TAM_PIXEL_UM:.5f} µm/pixel")
    print(f"Frames               : {NUM_FRAMES}  ({FPS} fps × {TOTAL_TIME} s)\n")

    for i in range(num_particles):
        d_um  = float(diameters_um[i])
        d_px  = d_um / TAM_PIXEL_UM
        s_ums = float(speeds_um_s[i])
        s_px  = s_ums / TAM_PIXEL_UM / FPS   # px / frame

        margin = int(np.ceil(d_px))
        x = np.random.randint(margin, IMAGE_SIZE - margin)
        y = np.random.randint(margin, IMAGE_SIZE - margin)
        angle = np.random.uniform(0, 2 * np.pi)

        initial_positions.append((x, y))

        particles.append({
            "x"              : float(x),
            "y"              : float(y),
            "angle"          : angle,
            "preferred_angle": angle,
            "speed"          : s_px,
            "diameter_px"    : d_px,
        })

        trajectories[i]["x"].append(float(x))
        trajectories[i]["y"].append(float(y))

        print(f"  Particle {i+1:>3d}: "
              f"diameter = {d_um:5.2f} µm | "
              f"speed = {s_ums:6.2f} µm/s | "
              f"init pos = ({x}, {y}) px")

    return particles, trajectories, initial_positions


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 – MAIN SIMULATION LOOP (FRAME GENERATION)
# ══════════════════════════════════════════════════════════════════════════════

def run_simulation(particles, trajectories, output_dir, cfg):
    """
    Generate one PNG per frame, record positions, and compile the AVI video.

    Angular deviation increases linearly from 15° to 90° over the simulation,
    producing a gradually more diffusive random walk.

    Returns
    -------
    frames : list of numpy arrays (RGB images)
    """
    frames = []

    bg_color       = cfg["bg_color"]
    particle_color = cfg["particle_color"]

    print(f"\nGenerating {NUM_FRAMES} frames …")

    for frame_id in range(NUM_FRAMES):
        fig, ax = plt.subplots(
            figsize=(IMAGE_SIZE / 100, IMAGE_SIZE / 100), dpi=100
        )
        ax.set_xlim(0, IMAGE_SIZE)
        ax.set_ylim(0, IMAGE_SIZE)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.set_facecolor(bg_color)

        # Angular deviation window (grows over time → more diffusive)
        fraction          = frame_id / NUM_FRAMES
        min_dev           = np.deg2rad(15)
        max_dev           = np.deg2rad(90)
        current_deviation = min_dev + (max_dev - min_dev) * fraction

        for idx, p in enumerate(particles):
            # Draw particle
            circle = plt.Circle(
                (p["x"], p["y"]), p["diameter_px"] / 2.0, color=particle_color
            )
            ax.add_patch(circle)

            # Choose next angle (bias: right-moving component)
            for attempt in range(11):
                deviation = np.random.uniform(-current_deviation, current_deviation)
                candidate  = p["preferred_angle"] + deviation
                if np.cos(candidate) > 0:
                    p["angle"] = candidate
                    break
                if attempt == 10:
                    p["angle"] = p["preferred_angle"]   # fallback

            # Update position
            p["x"] += p["speed"] * np.cos(p["angle"])
            p["y"] += p["speed"] * np.sin(p["angle"])

            trajectories[idx]["x"].append(p["x"])
            trajectories[idx]["y"].append(p["y"])

        # Save frame
        fname = os.path.join(output_dir, f"frame_{frame_id:03d}.png")
        plt.savefig(fname, dpi=100, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        frames.append(imageio.v2.imread(fname))

        # Progress feedback every 50 frames
        if (frame_id + 1) % 50 == 0 or frame_id == NUM_FRAMES - 1:
            print(f"  … frame {frame_id + 1}/{NUM_FRAMES}")

    # Compile video
    video_path = os.path.join(output_dir, "random_walk_particles.avi")
    imageio.mimsave(video_path, frames, fps=FPS, format="FFMPEG")
    print(f"\nVideo saved: {video_path}")

    return frames


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 – TRAJECTORY PLOTS (PIXELS AND MICROMETERS)
# ══════════════════════════════════════════════════════════════════════════════

def plot_trajectories(trajectories, num_particles, output_dir):
    """Save trajectory plots in pixel and micrometer coordinates."""

    # --- Pixel coordinates ---
    fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(0, IMAGE_SIZE)
    ax.set_aspect("equal")
    ax.set_title("Particle Trajectories")
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")

    for i in range(num_particles):
        xs, ys = trajectories[i]["x"], trajectories[i]["y"]
        ax.plot(xs, ys, linewidth=1)
        ax.scatter(xs[0],  ys[0],  marker="o", s=20)   # start
        ax.scatter(xs[-1], ys[-1], marker="x", s=30)   # end

    path_px = os.path.join(output_dir, "trajectories.png")
    fig.savefig(path_px, bbox_inches="tight")
    plt.close(fig)
    print(f"Trajectories (pixels)     : {path_px}")

    # --- Micrometer coordinates ---
    image_size_um = IMAGE_SIZE * TAM_PIXEL_UM

    fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
    ax.set_xlim(0, image_size_um)
    ax.set_ylim(0, image_size_um)
    ax.set_aspect("equal")
    ax.set_title("Particle Trajectories")
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("y [µm]")

    for i in range(num_particles):
        xs_um = np.array(trajectories[i]["x"]) * TAM_PIXEL_UM
        ys_um = np.array(trajectories[i]["y"]) * TAM_PIXEL_UM
        ax.plot(xs_um, ys_um, linewidth=1)
        ax.scatter(xs_um[0],  ys_um[0],  marker="o", s=20)
        ax.scatter(xs_um[-1], ys_um[-1], marker="x", s=30)

    path_um = os.path.join(output_dir, "trajectories_um.png")
    fig.savefig(path_um, bbox_inches="tight")
    plt.close(fig)
    print(f"Trajectories (micrometers): {path_um}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 – CSV EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def export_csv(trajectories, num_particles, output_dir):
    """Export position data as CSV in both pixel and micrometer units."""

    frames_len = max(len(t["x"]) for t in trajectories)
    frames_idx = list(range(frames_len))
    time_s     = np.array(frames_idx) / FPS

    # Pixel table
    data_px = {"frame": frames_idx}
    for i in range(num_particles):
        xs = list(trajectories[i]["x"])
        ys = list(trajectories[i]["y"])
        xs += [np.nan] * (frames_len - len(xs))
        ys += [np.nan] * (frames_len - len(ys))
        data_px[f"particle{i}_x_px"] = xs
        data_px[f"particle{i}_y_px"] = ys

    csv_px = os.path.join(output_dir, "trajectories_px.csv")
    pd.DataFrame(data_px).to_csv(csv_px, index=False)
    print(f"CSV (pixels)     : {csv_px}")

    # Micrometer table
    data_um = {"frame": frames_idx, "time_s": time_s}
    for i in range(num_particles):
        xs = np.array(trajectories[i]["x"]) * TAM_PIXEL_UM
        ys = np.array(trajectories[i]["y"]) * TAM_PIXEL_UM
        if len(xs) < frames_len:
            xs = np.concatenate([xs, np.full(frames_len - len(xs), np.nan)])
            ys = np.concatenate([ys, np.full(frames_len - len(ys), np.nan)])
        data_um[f"particle{i}_x_um"] = xs
        data_um[f"particle{i}_y_um"] = ys

    csv_um = os.path.join(output_dir, "trajectories_um.csv")
    pd.DataFrame(data_um).to_csv(csv_um, index=False)
    print(f"CSV (micrometers): {csv_um}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 – SPEED ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def plot_and_export_speeds(trajectories, num_particles, output_dir):
    """
    1. Plot instantaneous speed vs time for every particle.
    2. Compute and export per-particle mean speeds to CSV.
    """

    # Instantaneous speed plot
    fig, ax = plt.subplots(figsize=(12, 5), dpi=120)

    means = []
    for i in range(num_particles):
        xs_um = np.asarray(trajectories[i]["x"], float) * TAM_PIXEL_UM
        ys_um = np.asarray(trajectories[i]["y"], float) * TAM_PIXEL_UM
        dx = np.diff(xs_um)
        dy = np.diff(ys_um)
        v  = np.hypot(dx, dy) * FPS           # µm/s
        t  = np.arange(len(v)) / FPS
        ax.plot(t, v, label=f"particle {i}")
        means.append(float(np.nanmean(v)))

    ax.set_title("Instantaneous Speeds")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Speed [µm/s]")
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(ncol=2, fontsize=8)
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=False, useOffset=False))
    plt.tight_layout()

    vel_path = os.path.join(output_dir, "speeds_instantaneous_um_s.png")
    fig.savefig(vel_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Speed plot       : {vel_path}")

    # Per-particle mean speed report
    print("\nMean speeds per particle:")
    for i, m in enumerate(means):
        print(f"  Particle {i+1:>3d}: {m:.2f} µm/s")
    print(f"  Overall mean  : {np.nanmean(means):.2f} µm/s")

    # CSV summary
    df = pd.DataFrame({
        "particle"      : list(range(num_particles)),
        "mean_speed_um_s": means,
    })
    csv_path = os.path.join(output_dir, "speed_summary_means.csv")
    df.to_csv(csv_path, index=False)
    print(f"Speed summary CSV: {csv_path}")

    return means


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 – QUIVER (VELOCITY VECTOR FIELD) PLOT
# ══════════════════════════════════════════════════════════════════════════════

def plot_quiver(trajectories, num_particles, means, output_dir):
    """
    Quiver plot: velocity vectors overlaid on trajectories.
    Arrow color encodes instantaneous speed (viridis).
    """

    fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Magnitude and Direction of Velocity (µm/s)")
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("y [µm]")
    ax.margins(0.05)

    step       = max(1, NUM_FRAMES // 20)
    arrow_gain = 2.5
    mean_speed = float(np.nanmean(means))
    band       = 0.10
    vmin       = max(0.0, mean_speed * (1 - band))
    vmax       = mean_speed * (1 + band)
    norm       = Normalize(vmin=vmin, vmax=vmax)

    q_for_cbar = None
    for i in range(num_particles):
        xs_um = np.array(trajectories[i]["x"], float) * TAM_PIXEL_UM
        ys_um = np.array(trajectories[i]["y"], float) * TAM_PIXEL_UM

        ax.plot(xs_um, ys_um, linewidth=0.8, alpha=0.45, zorder=1)

        dx    = np.diff(xs_um)
        dy    = np.diff(ys_um)
        speed = np.hypot(dx, dy) * FPS

        idx = np.arange(0, len(dx), step)
        X0  = xs_um[:-1][idx]
        Y0  = ys_um[:-1][idx]
        U   = (dx[idx] * FPS) * arrow_gain
        V   = (dy[idx] * FPS) * arrow_gain
        C   = speed[idx]

        q = ax.quiver(
            X0, Y0, U, V, C,
            angles="xy", scale_units="xy", scale=1,
            pivot="mid",
            width=0.0035, alpha=0.95, zorder=2,
            headlength=6, headwidth=5, headaxislength=5,
            cmap="viridis", norm=norm,
        )
        if q_for_cbar is None:
            q_for_cbar = q

    if q_for_cbar is not None:
        cbar = plt.colorbar(q_for_cbar, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label("Speed [µm/s]")
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        cbar.ax.yaxis.get_offset_text().set_visible(False)
        cbar.update_ticks()

    plt.tight_layout()
    quiver_path = os.path.join(output_dir, "trajectories_quiver_um.png")
    fig.savefig(quiver_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Quiver plot      : {quiver_path}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10 – ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # 1. Interactive configuration
    cfg = configure_parameters()

    # 2. Output directory
    output_dir = make_output_dir(cfg)
    print(f"\nOutput directory: {output_dir}/\n")

    # 3. Initialise particles
    particles, trajectories, initial_positions = init_particles(cfg)

    # 4. Run simulation (frame generation + video)
    run_simulation(particles, trajectories, output_dir, cfg)

    # 5. Final positions summary
    print("\nParticle movements summary:")
    for i, p in enumerate(particles):
        xi, yi = initial_positions[i]
        print(f"  Particle {i+1:>3d}: "
              f"({xi:.1f}, {yi:.1f}) px  →  ({p['x']:.1f}, {p['y']:.1f}) px")

    # 6. Trajectory plots
    print("\nGenerating plots …")
    plot_trajectories(trajectories, cfg["num_particles"], output_dir)

    # 7. CSV export
    export_csv(trajectories, cfg["num_particles"], output_dir)

    # 8. Speed analysis
    means = plot_and_export_speeds(trajectories, cfg["num_particles"], output_dir)

    # 9. Quiver plot
    plot_quiver(trajectories, cfg["num_particles"], means, output_dir)

    print("\n✓ Simulation complete. All outputs saved to:", output_dir)


if __name__ == "__main__":
    main()
