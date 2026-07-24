import cv2
import numpy as np

# ===========================
# Paramètres généraux
# ===========================

IMAGE_SIZE = (256, 256)

# Détection de la feuille (vert)
LOWER_GREEN = np.array([25, 40, 40])
UPPER_GREEN = np.array([95, 255, 255])

# Détection de la rouille (orange / marron)
LOWER_RUST = np.array([5, 50, 50])
UPPER_RUST = np.array([25, 255, 255])

def load_image(image_path: str):
    """
    Charge une image depuis le disque.

    Parameters
    ----------
    image_path : str
        Chemin de l'image.

    Returns
    -------
    numpy.ndarray
        Image chargée au format BGR.

    Raises
    ------
    FileNotFoundError
        Si l'image est introuvable.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Impossible de charger : {image_path}"
        )

    return image

def resize_image(image):
    """
    Redimensionne une image.

    Parameters
    ----------
    image : ndarray

    Returns
    -------
    ndarray
    """

    return cv2.resize(image, IMAGE_SIZE)

def segment_leaf(image):
    """
    Isole uniquement la feuille.

    Returns
    -------
    leaf_mask
    """

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    leaf_mask = cv2.inRange(
        hsv,
        LOWER_GREEN,
        UPPER_GREEN
    )

    return leaf_mask

def extract_pct_rouille(image, leaf_mask):
    """
    Calcule le pourcentage de pixels de rouille.
    """

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    rust_mask = cv2.inRange(
        hsv,
        LOWER_RUST,
        UPPER_RUST
    )

    rust_pixels = cv2.countNonZero(rust_mask)

    leaf_pixels = cv2.countNonZero(leaf_mask)

    if leaf_pixels == 0:
        return 0

    return rust_pixels / leaf_pixels

def extract_rugosite(image):
    """
    Calcule la rugosité avec Sobel.
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    sobel_x = cv2.Sobel(
        gray,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    sobel_y = cv2.Sobel(
        gray,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    gradient = np.sqrt(
        sobel_x**2 + sobel_y**2
    )

    return gradient.mean()

def extract_green_uniformity(image, leaf_mask):
    """
    Mesure l'homogénéité du vert.

    Plus la variance est élevée,
    plus la feuille est hétérogène.
    """

    green_channel = image[:, :, 1]

    pixels = green_channel[leaf_mask > 0]

    if len(pixels) == 0:
        return 0

    return np.var(pixels)

def extract_features(image_path):
    """
    Extrait toutes les caractéristiques d'une image.
    """

    image = load_image(image_path)

    image = resize_image(image)

    leaf_mask = segment_leaf(image)

    pct_rouille = extract_pct_rouille(
        image,
        leaf_mask
    )

    rugosite = extract_rugosite(image)

    green_uniformity = extract_green_uniformity(
        image,
        leaf_mask
    )

    return {
        "pct_rouille": pct_rouille,
        "rugosite": rugosite,
        "green_uniformity": green_uniformity
    }

features = extract_features(
    "dataset/saines/Corn_Health (12).jpg"
)

print(features)