import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)


def preprocess_image(img):
    img = img.convert('RGB')
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr