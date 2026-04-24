import utilities as ut
import numpy as np
import matplotlib.pyplot as plt
import random
import math
from scipy.ndimage import gaussian_filter

def scale_sample(sample, factor):
    """
    Normalizes an image to the range [0, 1] and scales it by a given factor.

    Parameters:
    sample (array-like): Input image or array to be scaled.
    factor (float): Scaling factor to multiply the normalized image.

    Returns:
    array-like: Scaled version of the input image with values in [0, factor].
    """
    # Find the minimum and maximum values in the input sample
    minVal = np.min(sample)
    maxVal = np.max(sample)

    # Normalize the sample to the range [0, 1]
    object = (sample - minVal) / (maxVal - minVal)

    # Scale the normalized image by the specified factor
    object = object * factor

    return object


def scale_field(image, min_val=0, max_val=1, phase=False):
    """
    Scales a field (image or array) to a specified range, optionally for phase representation.

    Parameters:
    image (array-like): Input 2D array to scale.
    min_val (float): Minimum value of the output range.
    max_val (float): Maximum value of the output range.
    phase (bool): If True, scales the result to [-π, π] or [0, 2π] instead of [min_val, max_val].

    Returns:
    array-like: Scaled version of the input array.
    """
    image = np.array(image, dtype=np.float32)

    # Normalize to [0, 1]
    norm = image - np.min(image)
    if np.max(norm) != 0:
        norm = norm / np.max(norm)
    else:
        norm = np.zeros_like(image)

    # Scale
    if phase:
        scaled = norm * (2 * np.pi) - np.pi  # Output in [-π, π]
    else:
        scaled = norm * (max_val - min_val) + min_val

    return scaled


def contrast_fringes(hologram, R, waves):
    M, N = hologram.shape
    u0 = N // 2
    v0 = M // 2

    u, v = np.meshgrid(np.arange(N), np.arange(M))
    u = u - u0
    v = v - v0

    H = 1 - np.exp(-(u ** 2 + v ** 2) / (2 * R ** 2))
    C = np.fft.fft2(hologram)
    CH = C * np.fft.ifftshift(H)
    ch = np.fft.ifft2(CH)

    ib = C * np.fft.ifftshift(np.exp(-(u ** 2 + v ** 2) / (2 * R ** 2)))
    background = np.fft.ifft2(ib)

    s = spiralTransform(ch)
    s = np.abs(s)

    fringeNorm = np.cos(np.arctan2(s, ch.real))

    modulation = np.abs(ch + 1j * s)

    max_modulation = np.max(modulation)
    min_modulation = np.min(modulation)

    modulation_mask = pseudo_structured_mask(M, N, waves)

    gamma = gamma_function(M, N, low = 0.6, high = 8.0, smoothness=10)

    # Normalización de gamma al rango [min_modulation, max_modulation]
    gamma_min = np.min(gamma)
    gamma_max = np.max(gamma)

    # Evitar división por cero si todos los valores de gamma son iguales
    if gamma_max != gamma_min:
        gamma_scaled = min_modulation + ((gamma - gamma_min) / (gamma_max - gamma_min)) * (max_modulation - min_modulation)
    else:
        gamma_scaled = np.full_like(gamma, fill_value=(max_modulation + min_modulation) / 2)

    modulationNew = gamma * np.abs(modulation) * modulation_mask

    ut.imageShow(modulationNew, 'modulationNew')

    hologramNew = abs(background + modulationNew * fringeNorm)

    return hologramNew


def spiralTransform(c):
    """
    Computes the spiral phase transform of a complex-valued 2D array c.
    This corresponds to the quadrature component modulated by a spiral phase factor.

    Based on:
    Kieran G. Larkin, Donald J. Bone, and Michael A. Oldfield,
    "Natural demodulation of two-dimensional fringe patterns. I.
    General background of the spiral phase quadrature transform,"
    J. Opt. Soc. Am. A 18, 1862-1870 (2001)
    """

    try:
        TH = np.max(np.abs(c))
        if np.mean(np.real(c)) > 0.01 * TH:
            print("Warning: Input must be DC filtered")

        NR, NC = c.shape

        # Create normalized frequency coordinates in [-1, 1)
        x = np.linspace(-1, 1, NC, endpoint=False)
        y = np.linspace(-1, 1, NR, endpoint=False)
        X, Y = np.meshgrid(x, y)

        # Convert to polar coordinates
        Theta = np.arctan2(Y, X)

        # Spiral filter (vortex definition)
        H = np.exp(-1j * Theta)

        # Apply spiral filter in Fourier domain
        C = np.fft.fft2(c)
        CH = C * np.fft.ifftshift(H)

        # Inverse transform and apply complex conjugate (for coordinate system consistency)
        sd = np.conj(np.fft.ifft2(CH))


        return sd

    except Exception as e:
        raise e


def pseudo_structured_mask(M, N, numWaves):
    """
        Generates a smooth, pseudo-structured amplitude mask with random wave patterns.

        Parameters:
        sz (tuple): Size of the mask (rows, cols)
        numWaves (int): Number of random low-frequency waves to combine

        Returns:
        mask (ndarray): Smooth amplitude variation mask normalized to [0.8, 1.2]
        """

    X, Y = np.meshgrid(np.arange(1, N + 1), np.arange(1, M + 1))
    mask = np.zeros((N, M), dtype=np.float64)

    for _ in range(numWaves):
        fx = np.random.rand() * 0.01  # low frequency for smoothness
        fy = np.random.rand() * 0.01
        phase = np.random.rand() * 2 * np.pi
        mask += np.cos(2 * np.pi * (fx * X + fy * Y) + phase)

    # Normalize mask
    mask = 0.4 + (0.9 - 0.4) * ((mask - np.min(mask)) / (np.max(mask) - np.min(mask)))
    #ut.imageShow(mask, 'mask')

    return mask


def gamma_function(M, N, low=0.6, high=8.0, smoothness=10):

    random_map = np.random.uniform(low, high, size=(M, N))
    gamma = gaussian_filter(random_map, sigma=smoothness)
    gamma = (gamma - np.min(gamma)) / (np.max(gamma) - np.min(gamma))
    gamma = low + (high - low) * gamma
    ut.imageShow(gamma, 'Gamma')
    
    return gamma


def add_structured_noise_8bit(image_uint8, scale=20, amplitude=30):
    """
    Adds structured noise to an 8-bit image and keeps the result in [0, 255].

    Parameters:
    - image_uint8: Input image as uint8 (range [0, 255])
    - scale: Controls the spatial smoothness of the noise
    - amplitude: Max amplitude of the structured noise (in 8-bit units)

    Returns:
    - Noisy image as uint8
    """
    # Convert to float for processing
    image = image_uint8.astype(np.float32)

    # Generate low-frequency structured noise
    noise = np.random.normal(0.0, 1.0, size=image.shape)
    noise_fft = np.fft.fft2(noise)
    fx = np.fft.fftfreq(image.shape[1])
    fy = np.fft.fftfreq(image.shape[0])
    FX, FY = np.meshgrid(fx, fy)
    gaussian_filter = np.exp(- (FX**2 + FY**2) * (scale**2))

    structured = np.real(np.fft.ifft2(noise_fft * gaussian_filter))
    structured = (structured - structured.min()) / (structured.max() - structured.min())  # Normalize to [0,1]
    structured = amplitude * (structured - 0.5)  # Center around 0, amplitude = max variation in ±

    # Add structured noise to image
    noisy_image = image + structured

    # Clip to 8-bit range and convert back
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)

    return noisy_image


def add_speckle_noise(obj, speckle_std=0, speckle_phase=0.5, visualization=False):
    """
    Adds speckle noise to a pure phase object.

    Parameters:
    obj (array-like): Normalized input object (values in [0, 1]).
    speckle_amp (float): Standard deviation of the speckle noise.
    speckle_phase (float): Standard deviation of the speckle noise.
    visualization (bool): If True, displays the noise histogram and speckle pattern.

    Returns:
    array-like: Phase object with speckle noise in the range [-π, π].
    """
    obj_amp = scale_field(obj, min_val=0, max_val=1, phase=False)
    phase_object = scale_field(obj, phase=True)  # fase en [-π, π]

    # Add noise to the amplitude object
    noise_amp = 1 + np.random.normal(0, speckle_std, size=obj_amp.shape)
    amp_noisy = np.clip(obj_amp * noise_amp, 0.3, 1)

    # Normalized object to phase range
    noise = np.random.normal(loc=0, scale=speckle_phase, size=phase_object.shape)

    # Add noise to the phase object
    noisy_phase = phase_object + noise

    # Normalize resulting phase back to [-π, π]
    noisy_phase = scale_field(noisy_phase, phase=True)

    # Build complex wave
    obj_complex = 16 * amp_noisy * np.exp(1j * noisy_phase)
    # Optional visualization
    if visualization:
        hist, bins = np.histogram(noise, bins=30, density=True)
        bin_centers = 0.5 * (bins[1:] + bins[:-1])

        plt.figure(figsize=(10, 4))
        plt.plot(bin_centers, hist, color='blue')
        plt.title('Histogram of Speckle Noise Distribution')
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.grid(True)
        plt.show()

        ut.imageShow(noise, 'Speckle Noise')

    return obj_complex


def add_speckle_noise_1(obj, speckle_amp=0, speckle_phase=0.2, R_limit=1, visualization=False):
    """
    Adds speckle noise to a pure phase object using simulated speckle from phase randomness
    through a circular aperture.

    Parameters:
    obj (array-like): Normalized input object (values in [0, 1]).
    speckle_amp (float): Attenuation factor for speckle amplitude.
    speckle_phase (float): Attenuation factor for speckle phase.
    R_limit (float): Normalized radius for the circular aperture.
    visualization (bool): If True, displays the speckle pattern.

    Returns:
    array-like: Complex object with simulated speckle noise.
    """
    R_limit = 0.5
    sample = np.array(obj)
    [grid_sizeX, grid_sizeY] = sample.shape

    # ======= Generate simulated speckle =======
    x = np.linspace(-1, 1, grid_sizeX)
    y = np.linspace(-1, 1, grid_sizeY)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)

    # Circular pupil
    GPupil_abs = np.ones((grid_sizeX, grid_sizeY))
    R_norm = R / R_limit
    GPupil_abs[R_norm > 1] = 0

    # Random phase
    random_phase = np.exp(1j * 2 * np.pi * np.random.rand(grid_sizeX, grid_sizeY))
    phaseRand = GPupil_abs * np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(random_phase)))
    speckle_field = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(phaseRand)))

    # Normalize amplitude and phase of speckle field
    #speckle_amp_map = np.abs(speckle_field)
    #speckle_amp_map /= speckle_amp_map.max()
    #speckle_phase_map = np.angle(speckle_field)
    speckle_amp_map = scale_field(speckle_field, min_val=0, max_val=16, phase=False)
    speckle_phase_map = np.angle(speckle_field)
    speckle_phase_map = scale_field(speckle_phase_map, phase=True)


    # Apply amplitude and phase weights
    speckle_complex = (1 + speckle_amp * (speckle_amp_map - 1)) * np.exp(1j * speckle_phase * speckle_phase_map)

    # ======= Convert object to complex field =======
    obj_amp = np.clip(sample, 0, 1)
    obj_phase = (sample - sample.min()) / (sample.max() - sample.min()) * 2 * np.pi - np.pi  # scale to [-π, π]
    obj_complex = 5000 * obj_amp * np.exp(1j * obj_phase)

    # ======= Multiply speckle =======
    obj_with_speckle = obj_complex * speckle_complex

    # Optional visualization
    if visualization:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(np.abs(speckle_complex), cmap='gray')
        plt.title('Amplitud del speckle')
        plt.colorbar()

        plt.subplot(1, 2, 2)
        plt.imshow(np.angle(speckle_complex), cmap='twilight')
        plt.title('Fase del speckle')
        plt.colorbar()
        plt.tight_layout()
        plt.show()

    return obj_with_speckle


def image_system(obj_wave, dxy, tubLens, mo, lambda_, moNA):
    """
    Simulates the effect of an optical imaging system (microscope objective + tube lens)
    on a complex object wave.

    Parameters:
    obj_wave (2D array): Complex field representing the object wave.
    dxy (float): Pixel pitch at the object plane (in meters).
    tubLens (float): Focal length of the tube lens (in meters).
    mo (float): Microscope objective magnification.
    lambda_ (float): Illumination wavelength (in meters).
    moNA (float): Numerical aperture of the microscope objective.

    Returns:
    obj_image_system (2D array): Output field after passing through the imaging system.
    outputPitch (float): Pixel pitch in the image plane (after the system).
    ef_rad (float): Effective pupil radius used in the spatial filtering.
    M, N.:
    """

    # Get the dimensions of the input object wave
    M, N = obj_wave.shape

    # Apply Fourier Transform to simulate effect of first lens (objective lens)
    field_after_lens = ut.ft(obj_wave)

    # Compute the focal length of the microscope objective using the tube lens and magnification
    objective_focal = tubLens / mo

    # Compute effective pixel pitch at the objective lens plane
    pitch_firstLens = (lambda_ * objective_focal) / (M * (dxy / mo))

    # Calculate pupil radius based on numerical aperture and pixel size
    pupil_radius = (moNA * tubLens) / (mo * pitch_firstLens)

    # Generate circular pupil function centered in the array
    pupil, ef_rad = ut.circularMask(M, N, pupil_radius, center=None, visualization=False)

    # Apply the pupil as a spatial filter in the frequency domain
    spatial_filter = field_after_lens * pupil

    # Inverse Fourier Transform to return to spatial domain after imaging system
    obj_image_system = ut.ift(spatial_filter)

    # Compute output pixel pitch in the image plane after the tube lens
    outputPitch = (lambda_ * tubLens) / (pitch_firstLens * M)

    return obj_image_system, outputPitch, ef_rad, M, N


def random_coordinates(width, height, ef_rad):
    """
    Generate random coordinates along diagonal corners with specific constraints.

    Args:
        width, height: Image dimensions
        ef_rad: Radius constraint for coordinate generation
    Returns:
        tuple: (x, y) coordinates
    """
    p = 10  # Padding value for coordinate generation
    # Randomly choose a corner: 0 for top-right, 1 for bottom-left
    corner = random.choice([0, 1])
    # Generate an angle of 45 degrees (pi/4) along the diagonal
    theta = random.choice([np.pi / 4, 7 * np.pi / 4])
    # Calculate a random distance in the range [2*radius - p, 2*radius]
    R = random.uniform(3 * ef_rad, 3 * ef_rad + p) 
    print(f"R: {R}")
    # Calculate the relative coordinates from the origin (0,0)
    x_rel = R * math.cos(theta)
    y_rel = R * math.sin(theta)
    corner = 0
    if corner == 0:  # top-right corner
        x = width - x_rel
        y = y_rel
    else:  # bottom-left corner
        x = x_rel
        y = height - y_rel

    # Randomly decide if the coordinates will be integers or floats with 2 decimal places
    if random.choice([True, False]):
        x = round(x)
        y = round(y)
    else:
        x = round(x, 2)
        y = round(y, 2)
    
    print(f"Coordinates: ({x}, {y})")

    return (x, y)


def refWave(wavelength, dxy, M, N, ef_rad):
    """
    Generates an off-axis reference wave for digital holography simulations.

    Parameters:
    wavelength (float): Illumination wavelength (in meters).
    dxy (float): Pixel pitch (sampling interval) in meters.
    M (int): Number of rows (height of the field).
    N (int): Number of columns (width of the field).
    ef_rad (float): Effective radius used to define the pupil (used to limit spatial frequencies).

    Returns:
    ref_wave (2D complex array): Complex reference wave with off-axis tilt.
    """
    # Wavenumber
    k = (2 * np.pi) / wavelength

    # Select random spatial frequency coordinates within the pupil
    #fx, fy = random_coordinates(M, N, ef_rad)  # esto lo cambio para que no sea aleatorio
    fx, fy = 623, 165

    # Create spatial coordinate grids centered at zero
    m, n = np.meshgrid(np.arange(-M // 2, M // 2), np.arange(-N // 2, N // 2), indexing='ij')

    # Compute tilt angles from selected frequency shifts
    theta_x = np.arcsin(fx * wavelength / (N * dxy))
    theta_y = np.arcsin(fy * wavelength / (M * dxy))

    # Generate off-axis reference wave with plane tilt
    ref_wave = np.exp(1j * k * (np.sin(theta_x) * n * dxy + np.sin(theta_y) * m * dxy))

    return ref_wave


def hologram(obj_wave, ref_wave):
    """
    Computes the hologram by simulating the interference pattern
    between an object wave and a reference wave.

    Parameters:
    obj_wave (2D complex array): Complex field of the object wave.
    ref_wave (2D complex array): Complex field of the reference wave.

    Returns:
    2D array: Real-valued intensity hologram.
    """
    # Coherent superposition
    total_field = obj_wave + ref_wave

    # Hologram
    hologram = np.abs(total_field)**2

    return hologram


# Function to propagate an optical field using the Angular Spectrum approach
def angularSpectrum(field, width, height, wavelength, distance, dxy):
    # Inputs:
    # field - complex field
    # width - size image Y
    # height - size image X
    # wavelength - wavelength
    # z - propagation distance
    # dxy - sampling pitches
    field = np.array(field)
    X, Y = np.meshgrid(np.arange(-height / 2, height/ 2), np.arange(-width / 2, width / 2), indexing='ij')

    dfx = 1 / (dxy * height)
    dfy = 1 / (dxy * width)

    field_spec = np.fft.fftshift(field)
    field_spec = np.fft.fft2(field_spec)
    field_spec = np.fft.fftshift(field_spec)

    kernel = np.power(1 / wavelength, 2) - (np.power(X * dfx, 2) + np.power(Y * dfy, 2))
    phase = np.exp2(1j * distance * 2 * math.pi * np.sqrt(kernel))

    tmp = field_spec * phase
    out = np.fft.ifftshift(tmp)
    out = np.fft.ifft2(out)
    out = np.fft.ifftshift(out)

    return out
