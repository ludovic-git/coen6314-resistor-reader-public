# Comments translated from French and rewritten with an AI assistant for the submission.
"""The project's only function that brings a photo to 640 x 640, like the Jaymarks
images: EXIF orientation applied, longer side scaled to 640, image centred, black
borders, no distortion. Used everywhere: own photos from both cameras, train, val and
test, and the frames of the live demo.
"""
from PIL import Image, ImageOps

SIZE = 640


def fit_640(image):
    """Photo turned upright and scaled down (longer side = 640), without the black borders."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    scale = SIZE / max(image.size)
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)


def pad_640(image):
    """Add the black borders to get 640 x 640, image centred."""
    square = Image.new("RGB", (SIZE, SIZE), "black")
    square.paste(image, ((SIZE - image.width) // 2, (SIZE - image.height) // 2))
    return square


def letterbox(image):
    return pad_640(fit_640(image))
