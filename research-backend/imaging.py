import io
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 20_000_000

def load_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Select an image smaller than 20 MB.')
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in {'PNG', 'JPEG'}:
                raise ValueError('Only PNG and JPEG images are supported.')
            if source.width * source.height > MAX_PIXELS:
                raise ValueError('Image exceeds the 20 megapixel limit.')
            source.load()
            return ImageOps.exif_transpose(source).convert('L')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('The file is not a readable PNG or JPEG image.') from exc

def preprocess(image, size=640, equalize=False):
    # Preserve aspect ratio; models must be trained with this exact transform.
    if equalize:
        image = ImageOps.equalize(image)
    return ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR, color=0)

def statistics(image):
    pixels = np.asarray(image, dtype=np.uint8)
    return {'width': image.width, 'height': image.height,
            'mean_intensity': float(pixels.mean()), 'std_intensity': float(pixels.std()),
            'dark_fraction': float((pixels < 10).mean()),
            'bright_fraction': float((pixels > 245).mean())}

def histogram(image):
    return np.bincount(np.asarray(image, dtype=np.uint8).ravel(), minlength=256)
