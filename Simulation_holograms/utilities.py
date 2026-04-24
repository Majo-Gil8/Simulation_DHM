'''
Utilities

This algorithm contains a specific function for operates wit DHM


Authors:        Raul Castaneda and Emmanuel Mazo
University:     EAFIT-SOPHIA RESEARCH GROUP
Creation date:  2025
version:        2.0
'''


# import lybraries
import numpy as np
from PIL import Image, ImageOps
from matplotlib import pyplot as plt
import imageio.v2 as imageio
import os
import cv2
from skimage.metrics import structural_similarity as ssim
from skimage.color import rgb2gray
from skimage.transform import resize
from skimage.metrics import mean_squared_error
import scipy.ndimage



def imageRead(namefile):
    """
    Reads an image file and converts it to grayscale.

    Parameters:
    namefile (str): Path to the image file.

    Returns:
    PIL.Image: Grayscale version of the input image.
    """
    # Open the image from the specified path
    imagen = cv2.imread(namefile, cv2.IMREAD_GRAYSCALE)

    # Convert the image to grayscale
    #loadImage = ImageOps.grayscale(imagen)

    return imagen


def imageShow(image, title):
    """
    Displays a grayscale image using matplotlib.

    Parameters:
    image (array-like): The image to display.
    title (str): The title shown above the image window.

    """
    # Display the image in grayscale
    plt.imshow(image, cmap='gray')

    # Set the title of the window
    plt.title(title)

    # Show the image
    plt.show()


def imgInfo(img):
    """
    Prints and returns the dimensions of an input image.

    Parameters:
    img (PIL.Image or similar): The input image.

    Returns:
    tuple: (width, height) of the image in pixels.
    """
    # Extract image dimensions
    width, height = img.size

    # Print image size information
    print(f"Image size: {width} x {height} pixels")

    return width, height


def amplitude(complexField, log=False):
    """
    Computes the amplitude of a complex field, with optional logarithmic scaling.

    Parameters:
    complexField (array-like): Input complex field.
    log (bool): If True, apply logarithmic scaling to the amplitude.

    Returns:
    array-like: Amplitude (or log-amplitude) of the complex field.
    """
    # Compute the absolute value (magnitude) of the complex field
    out = np.abs(complexField)

    # Apply logarithmic scaling if requested
    if log:
        # Avoid log(0) by adding a small epsilon
        epsilon = 1e-12
        out = 20 * np.log10(out + epsilon)

    return out


def phase(complexField):
    """
    Computes the phase of a complex field.

    Parameters:
    complexField (array-like): Input complex field (e.g., output of a Fourier transform or wavefield).

    Returns:
    array-like: Phase of the complex field, in radians (range: [-π, π]).
    """
    # Compute the phase (angle) of each complex value
    out = np.angle(complexField)

    return out


def ft(field):
    """
    Computes the 2D Fourier Transform of an input field and centers the zero-frequency component.

    Parameters:
    field (array-like): Input 2D field (e.g., amplitude or complex field).

    Returns:
    array-like: Centered 2D Fourier Transform of the input.
    """
    # Compute 2D Fourier Transform
    ft = np.fft.fftshift(field)

    ft = np.fft.fft2(ft)

    # Shift the zero-frequency component to the center of the spectrum
    ft = np.fft.fftshift(ft)

    return ft


def ift(field):
    """
    Computes the inverse 2D Fourier Transform of a field, with appropriate shifting.

    Parameters:
    field (array-like): Input 2D frequency-domain field.

    Returns:
    array-like: Spatial-domain reconstruction (complex values).
    """
    # Apply inverse shift to move the zero-frequency back to the corners
    field = np.fft.ifftshift(field)

    # Compute inverse 2D Fourier Transform
    ift = np.fft.ifft2(field)

    # Shift result to center the output (optional, useful for visualization)
    ift = np.fft.fftshift(ift)

    return ift


def circularMask(M, N, radius, center=None, visualization=False):
    """
    Creates a binary circular mask centered in a 2D array.

    Parameters:
    M (int): Number of rows in the mask (height).
    N (int): Number of columns in the mask (width).
    radius (float): Radius of the circle (in pixels).
    center (tuple, optional): Center (x, y) of the circle. If None, defaults to center of the array.
    visualization (bool): If True, displays the mask using matplotlib.

    Returns:
    mask (2D array): Binary circular mask (1 inside circle, 0 outside).
    effective_radius (float): Scaled radius used to define the mask (1.5 × input radius).
    """
    # Define center if not provided
    if center is None:
        cx, cy = N // 2, M // 2  # (x, y) order
    else:
        cx, cy = center

    # Create coordinate grid
    Y, X = np.ogrid[:M, :N]
    distance_from_center = np.sqrt((X - cx)**2 + (Y - cy)**2)

    # Scale the input radius for "effective" pupil mask
    effective_radius = radius * 1

    # Create mask: 1 inside the circle, 0 outside
    mask = np.zeros((M, N), dtype=np.float32)
    mask[distance_from_center <= effective_radius] = 1.0

    # Optional visualization
    if visualization:
        plt.imshow(mask, cmap='gray')
        plt.title(f'Circular Mask (Radius: {effective_radius:.2f})')
        plt.colorbar()
        plt.show()

    return mask, effective_radius


def normalize_to_uint8(image):
    """
    Normalizes a float image to uint8 (0–255).
    """
    image = image - np.min(image)
    image = image / np.max(image)  # Ahora está en [0, 1]
    image = (255 * image).astype(np.uint8)
    return image


def imageSave(image: np.ndarray, namefile: str, path: str = None):
    """
    Saves an image to a specified file path.

    Parameters:
    image: (np.ndarray) - Image data to be saved.
    namefile: (str) - name of the file to save, including extension (e.g., 'output.png').
    path: (str), optional - Directory where the image will be saved. Defaults to current working directory.
    """

    if path is None:
        path = os.getcwd()
    
    # Ensure directory exists
    os.makedirs(path, exist_ok=True)

    # Construct full file path
    full_path = os.path.join(path, namefile)

    image = normalize_to_uint8(image)
    # Save the image
    try:
        imageio.imwrite(full_path, image)
        print(f"Image saved as {full_path}")
    except Exception as e:
        print(f"Error saving image: {e}")


def rescale_histogram(img_uint8, lower=50, upper=220):
    """
    Rescales the intensity values of an 8-bit image to a new range [lower, upper].

    Parameters:
    img_uint8: np.ndarray. Input image as a NumPy array of dtype uint8 with pixel values in [0, 255].
    lower: int, optional. Lower bound of the new intensity range. Default is 50.
    upper: int, optional. Upper bound of the new intensity range. Default is 220.

    Returns:
    np.ndarray - Output image of dtype uint8 with pixel intensities rescaled to [lower, upper].
    """
    img = img_uint8.astype(np.float32)
    img_min, img_max = np.min(img), np.max(img)
    rescaled = (img - img_min) / (img_max - img_min)  # Normalize to [0,1]
    rescaled = rescaled * (upper - lower) + lower     # Scale to [lower, upper]
    return np.clip(rescaled, 0, 255).astype(np.uint8)


def adjust_contrast(image, alpha=1.0, beta=5):
    """
    Inverts the input image and adjusts its contrast and brightness.

    Parameters:
    image: np.ndarray. Input image as a NumPy array (grayscale or color) with dtype uint8.
    alpha: float, optional. Contrast scaling factor. Values >1 increase contrast, values <1 decrease it.
    beta: float, optional. Brightness adjustment. Positive values increase brightness, negative decrease.

    Returns:
    np.ndarray - The contrast and brightness adjusted image after inversion.
    """

    inverted_image = cv2.bitwise_not(image)
    adjusted_image = cv2.convertScaleAbs(inverted_image, alpha=alpha, beta=beta)

    return adjusted_image

import numpy as np

def generar_mascara_elimina_ordenes(FT_holo, R, R_DC=30):
    """
    Genera una máscara binaria para anular los órdenes ±1 en la TF de un holograma off-axis,
    enmascarando previamente el orden DC.

    Parámetros:
    - FT_holo: ndarray, transformada de Fourier del holograma (compleja o módulo).
    - R: radio de las máscaras circulares para los órdenes laterales.
    - R_DC: radio de la máscara para eliminar el orden DC (por defecto 30).

    Retorna:
    - mask: máscara binaria con ceros en los órdenes ±1.
    - centros: coordenadas [(x1, y1), (x2, y2)] de los centros detectados.
    """
    H, W = FT_holo.shape
    modulo = np.abs(FT_holo)
    
    # Centro de la imagen (DC)
    cx, cy = W // 2, H // 2
    Y, X = np.ogrid[:H, :W]
    
    # Enmascarar el DC
    dist_DC = (X - cx)**2 + (Y - cy)**2
    modulo[dist_DC <= R_DC**2] = 0  # eliminar influencia del DC
    
    # Dividir en cuadrantes
    q1 = modulo[0:cy, cx:]     # cuadrante 1
    q2 = modulo[0:cy, 0:cx]     # cuadrante 2
    q3 = modulo[cy:, 0:cx]      # cuadrante 3
    q4 = modulo[cy:, cx:]      # cuadrante 4

    # Coordenadas relativas de máximos
    max_q1 = np.unravel_index(np.argmax(q1), q1.shape)
    max_q2 = np.unravel_index(np.argmax(q2), q2.shape)
    max_q3 = np.unravel_index(np.argmax(q3), q3.shape)
    max_q4 = np.unravel_index(np.argmax(q4), q4.shape)

    # Coordenadas absolutas
    c1 = (max_q1[1] + cx, max_q1[0])           # Q1
    c2 = (max_q2[1], max_q2[0])                # Q2
    c3 = (max_q3[1], max_q3[0] + cy)           # Q3
    c4 = (max_q4[1] + cx, max_q4[0] + cy)      # Q4

    # Intensidades máximas
    i1, i2, i3, i4 = q1[max_q1], q2[max_q2], q3[max_q3], q4[max_q4]

    # Elegir el par de cuadrantes opuestos con mayor energía combinada
    pares = [((c1, c3), i1 + i3), ((c2, c4), i2 + i4)]
    pares_ordenados = sorted(pares, key=lambda x: x[1], reverse=True)
    (center1, center2) = pares_ordenados[0][0]

    # Construcción de máscara binaria
    mask = np.ones((H, W), dtype=np.uint8)
    for x0, y0 in [center1, center2]:
        dist = (X - x0)**2 + (Y - y0)**2
        mask[dist <= R**2] = 0

    return mask, [center1, center2]

def compute_metrics(img1, img2):
    # Asegúrate que ambas imágenes tengan el mismo tamaño
    if img1.shape != img2.shape:
        img2 = resize(img2, img1.shape, anti_aliasing=True)

    # Convierte a escala de grises si tienen 3 canales
    if img1.ndim == 3:
        img1 = rgb2gray(img1)
    if img2.ndim == 3:
        img2 = rgb2gray(img2)

    # Asegura que sean del mismo tipo
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    # Cálculo de MSE
    mse_val = mean_squared_error(img1, img2)

    # Cálculo de SSIM
    ssim_val = ssim(img1, img2, data_range=img2.max() - img2.min())

    return mse_val, ssim_val

def plot_two_images(img1, img2, title1='Imagen 1', title2='Imagen 2', cmap='gray'):
    """
    Muestra dos imágenes lado a lado con títulos opcionales.

    Parámetros:
    - img1: np.ndarray. Primera imagen.
    - img2: np.ndarray. Segunda imagen.
    - title1: str. Título para la primera imagen.
    - title2: str. Título para la segunda imagen.
    - cmap: str. Mapa de colores ('gray' por defecto).
    """
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    
    axs[0].imshow(img1 , cmap='gray')
    axs[0].set_title(title1)
    axs[0].axis('off')

    axs[1].imshow(img2 , cmap='gray')
    axs[1].set_title(title2)
    axs[1].axis('off')

    plt.tight_layout()
    plt.show()
    
import numpy as np

def generar_mascara_preserva_ordenes(FT_holo, R, R_DC=30):
    """
    Genera una máscara binaria para preservar únicamente los órdenes ±1
    en la TF de un holograma off-axis, enmascarando el resto (incluyendo el orden DC).

    Parámetros:
    - FT_holo: ndarray compleja, transformada de Fourier del holograma.
    - R: radio de las máscaras circulares para preservar ±1.
    - R_DC: radio del disco para eliminar el DC.

    Retorna:
    - mask: máscara binaria (1 en ±1, 0 en el resto).
    - centros: coordenadas [(x1, y1), (x2, y2)] de los centros de ±1.
    """
    H, W = FT_holo.shape
    modulo = np.abs(FT_holo)

    # Centro del holograma (DC)
    cx, cy = W // 2, H // 2
    Y, X = np.ogrid[:H, :W]

    # Eliminar DC para evitar sesgo
    dist_DC = (X - cx)**2 + (Y - cy)**2
    modulo[dist_DC <= R_DC**2] = 0

    # Dividir en cuadrantes
    q1 = modulo[0:cy, cx:]     # cuadrante 1
    q2 = modulo[0:cy, 0:cx]     # cuadrante 2
    q3 = modulo[cy:, 0:cx]      # cuadrante 3
    q4 = modulo[cy:, cx:]      # cuadrante 4

    # Localizar máximos por cuadrante
    max_q1 = np.unravel_index(np.argmax(q1), q1.shape)
    max_q2 = np.unravel_index(np.argmax(q2), q2.shape)
    max_q3 = np.unravel_index(np.argmax(q3), q3.shape)
    max_q4 = np.unravel_index(np.argmax(q4), q4.shape)

    # Coordenadas absolutas
    c1 = (max_q1[1] + cx, max_q1[0])           # Q1
    c2 = (max_q2[1], max_q2[0])                # Q2
    c3 = (max_q3[1], max_q3[0] + cy)           # Q3
    c4 = (max_q4[1] + cx, max_q4[0] + cy)      # Q4

    # Intensidades
    i1, i2, i3, i4 = q1[max_q1], q2[max_q2], q3[max_q3], q4[max_q4]

    # Elegir par opuesto de mayor energía
    pares = [((c1, c3), i1 + i3), ((c2, c4), i2 + i4)]
    pares_ordenados = sorted(pares, key=lambda x: x[1], reverse=True)
    (center1, center2) = pares_ordenados[0][0]

    # Inicializar máscara en ceros (todo bloqueado)
    mask = np.zeros((H, W), dtype=np.uint8)

    # Activar solo regiones circulares de ±1
    for x0, y0 in [center1, center2]:
        dist = (X - x0)**2 + (Y - y0)**2
        mask[dist <= R**2] = 1  # Solo estas regiones se preservan
    return mask, [center1, center2]

def degradar_holograma_FT(holograma, R_orden=100, sigma=8):
    """
    Simula un holograma más realista degradando su espectro excepto los órdenes ±1.

    - holograma: entrada real (simulado).
    - R_orden: radio para preservar los órdenes ±1.
    - sigma: sigma del filtro gaussiano en la TF.

    Retorna:
    - holograma_realista (complejo).
    """
    H, W = holograma.shape
    FT = np.fft.fftshift(np.fft.fft2(holograma))
    
    # Máscara para preservar ±1
    mask_preserva, centros = generar_mascara_preserva_ordenes(FT, R=R_orden)

    mask_preserva = amplitude(mask_preserva)
    imageShow(mask_preserva, 'Mask Preserva')

    # Componentes a preservar (±1)
    FT_preservar = FT * mask_preserva
    FT_preservar_1 = amplitude(FT_preservar, True)
    imageShow(FT_preservar_1, 'FT_preservar_')

    # Resto → aplicar filtro gaussiano
    FT_resto = FT * (1 - mask_preserva)
    FT_resto_filtrado = scipy.ndimage.gaussian_filter(FT_resto, sigma=sigma)

    # Combinar
    FT_degradado = FT_preservar + FT_resto_filtrado
    FT_degradado_1 = amplitude(FT_degradado, True)
    imageShow(FT_degradado_1, 'FT_degradado_')

    # Inversa → holograma degradado (realista)
    holograma_degradado = np.fft.ifft2(np.fft.ifftshift(FT_degradado))

    return holograma_degradado
