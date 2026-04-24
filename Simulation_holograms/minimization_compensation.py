################################################################################
# Title: cost_function                                                         #
#                                                                              #
# The function computing the cost function estimated by Eq. (8)                #  
#                                                                              #                                                                             
# Authors: Raul Castaneda and Ana Doblas                                       #
# Department of Electrical and Computer Engineering, The University of Memphis,# 
# Memphis, TN 38152, USA.                                                      #   
#                                                                              #
# Email: rcstdqnt@memphis.edu and adoblas@memphis.                            #
################################################################################

import numpy as np
import reference_wave
import cv2

def minimization_compensation(seed_maxPeak, wavelength, dxy, M, N, m, n, holo_filt, k, fx_0, fy_0):
    """
    Compute the cost function for hologram reconstruction optimization.
    
    This function implements a cost function that evaluates the quality of hologram 
    reconstruction based on the number of binary transitions in the phase distribution.
    A lower cost indicates better focusing.
    
    The algorithm:
    1. Generates a reference wave using current parameters
    2. Reconstructs the hologram
    3. Extracts and normalizes the phase
    4. Binarizes the phase
    5. Counts non-zero pixels as a measure of phase discontinuities
    
    Args:
        seed_maxPeak: Array [fx_max, fy_max] with current peak coordinates
        wavelength: Light wavelength used
        dxy: Pixel size (sampling interval)
        M, N: Dimensions of the hologram
        m, n: Coordinate grids
        holo_filt: Filtered hologram
        k: Wave number (2π/λ)
        fx_0, fy_0: Central frequencies
    
    Returns:
        float: Cost function value (lower is better)
    """
    # Initialize cost function value
    J = 0
    
    # Extract current peak coordinates
    fx_max = seed_maxPeak[0]  # x-coordinate of peak
    fy_max = seed_maxPeak[1]  # y-coordinate of peak
    
    # Generate reference wave using current parameters
    ref_wave = reference_wave.reference_wave(
        M, N, m, n, wavelength, dxy, fx_max, fy_max, k, fx_0, fy_0
    )
    
    # Reconstruct hologram by multiplying with reference wave
    holo_rec = holo_filt * ref_wave
    
    # Extract phase information
    phase = np.angle(holo_rec)
    
    # Normalize phase to range [0, 1]
    phase_normalized = cv2.normalize(
        phase, None, 
        alpha=0, beta=1, 
        norm_type=cv2.NORM_MINMAX, 
        dtype=cv2.CV_32F
    )

    # Convert to 8-bit grayscale (0-255)
    phase_save = np.uint8(255 * phase_normalized)

    # Binarize the image with threshold 25 (≈0.1 * 255)
    # This separates the phase into two regions
    _, ib = cv2.threshold(phase_save, 25, 255, cv2.THRESH_BINARY)

    # Compute cost as number of dark pixels
    # Lower number of dark pixels indicates better focusing
    J = M * N - np.sum(ib > 0)

    return J