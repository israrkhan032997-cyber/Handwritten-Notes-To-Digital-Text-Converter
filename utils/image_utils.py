"""Image loading and preprocessing (OpenCV)."""
import cv2
import numpy as np

MAX_SIDE = 2000
MIN_SIDE = 600


def load_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into a BGR image."""
    if not data:
        raise ValueError("The file is empty.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This file is not a readable image.")
    return image


def resize_image(image: np.ndarray) -> np.ndarray:
    """Enlarge tiny images and shrink huge ones."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
    elif longest < MIN_SIDE:
        scale = MIN_SIDE / longest
    else:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, size, interpolation=method)


def preprocess_image(image: np.ndarray, threshold: bool = True) -> np.ndarray:
    """Grayscale, resize, denoise and (optionally) threshold."""
    gray = cv2.cvtColor(resize_image(image), cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    if not threshold:
        return denoised
    # Adaptive threshold copes with shadows and uneven lighting.
    return cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
