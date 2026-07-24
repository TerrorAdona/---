import cv2
import numpy as np
from PIL import Image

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


#======================================================================================================
# ==========================================================
# Calcul du pourcentage de rouille
# ==========================================================

def calculate_rust_percentage(image):

    """
    Détecte les zones brunâtres correspondant
    aux symptômes de rouille.
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )


    # masque des couleurs brunes/oranges
    lower_rust = np.array(
        [5, 50, 20]
    )

    upper_rust = np.array(
        [25, 255, 255]
    )


    mask = cv2.inRange(
        hsv,
        lower_rust,
        upper_rust
    )


    rust_pixels = np.sum(mask > 0)


    total_pixels = image.shape[0] * image.shape[1]


    percentage = rust_pixels / total_pixels


    return percentage



# ==========================================================
# Calcul de la rugosité
# ==========================================================

def calculate_texture(image):

    """
    Mesure la rugosité de la feuille
    avec la variance du niveau de gris.
    """


    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


    texture = np.var(gray)


    return texture



# ==========================================================
# Uniformité du vert
# ==========================================================

def calculate_green_uniformity(image):

    """
    Mesure l'uniformité de la couleur verte.
    """


    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )


    green_channel = hsv[:,:,1]


    uniformity = np.var(
        green_channel
    )


    return uniformity



# ==========================================================
# Fonction principale utilisée par Streamlit
# ==========================================================

def extract_features(image_path):


    """
    Extrait les features d'une seule image.

    Retour :
    [
        pct_rouille,
        rugosite,
        green_uniformity
    ]
    """


    image = cv2.imread(
        image_path
    )


    if image is None:

        raise ValueError(
            "Impossible de charger l'image"
        )



    pct_rouille = calculate_rust_percentage(
        image
    )


    rugosite = calculate_texture(
        image
    )


    green_uniformity = calculate_green_uniformity(
        image
    )


    return np.array(
        [
            pct_rouille,
            rugosite,
            green_uniformity
        ]
    )



# ==========================================================
# Test local
# ==========================================================

if __name__ == "__main__":


    features = extract_features(
        "imgtst/test.jpg"
    )


    print(
        "Features extraites :"
    )

    print(features)

# features = extract_features(
#     "dataset/saines/Corn_Health (12).jpg"
# )

# print(features)

