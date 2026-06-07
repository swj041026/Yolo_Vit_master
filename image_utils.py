"""
图片验证与预处理工具模块
支持常见图片格式（JPG、PNG、BMP、TIFF、WEBP）的选择、预览和上传操作。
包含：
    - 文件格式验证
    - 文件大小限制（默认 20MB）
    - 图片读取与预处理
    - EXIF 方向自动校正
"""

import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ExifTags

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.gif'}
ALLOWED_MIME_TYPES = {
    'image/jpeg', 'image/png', 'image/bmp',
    'image/tiff', 'image/webp', 'image/gif'
}
MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


class ImageValidationError(Exception):
    pass


def validate_file_extension(file_path):
    ext = Path(file_path).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"不支持的图片格式: '{ext}'。"
            f"支持的格式: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    return ext


def validate_file_size(file_path_or_bytes):
    if isinstance(file_path_or_bytes, (str, Path)):
        file_size = os.path.getsize(file_path_or_bytes)
    elif isinstance(file_path_or_bytes, bytes):
        file_size = len(file_path_or_bytes)
    elif isinstance(file_path_or_bytes, io.BytesIO):
        file_path_or_bytes.seek(0, io.SEEK_END)
        file_size = file_path_or_bytes.tell()
        file_path_or_bytes.seek(0)
    else:
        file_size = 0

    if file_size == 0:
        raise ImageValidationError("文件为空，请上传有效的图片文件。")

    if file_size > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError(
            f"文件大小 ({file_size / (1024*1024):.1f}MB) 超过限制 "
            f"({MAX_FILE_SIZE_MB}MB)。请压缩或选择更小的图片。"
        )
    return file_size


def correct_exif_orientation(pil_image):
    try:
        exif = pil_image.getexif()
        if exif is None:
            return pil_image

        orientation_key = None
        for k, v in ExifTags.TAGS.items():
            if v == "Orientation":
                orientation_key = k
                break

        if orientation_key is None:
            return pil_image

        orientation = exif.get(orientation_key)
        if orientation is None:
            return pil_image

        rotate_map = {
            3: 180,
            6: 270,
            8: 90
        }

        if orientation in rotate_map:
            pil_image = pil_image.rotate(rotate_map[orientation], expand=True)

        if orientation == 2:
            pil_image = pil_image.transpose(Image.FLIP_LEFT_RIGHT)
        elif orientation == 4:
            pil_image = pil_image.transpose(Image.FLIP_TOP_BOTTOM)
        elif orientation == 5:
            pil_image = pil_image.rotate(270, expand=True).transpose(Image.FLIP_LEFT_RIGHT)
        elif orientation == 7:
            pil_image = pil_image.rotate(90, expand=True).transpose(Image.FLIP_LEFT_RIGHT)

        return pil_image
    except Exception:
        return pil_image


def read_image(input_data):
    if isinstance(input_data, (str, Path)):
        image = cv2.imread(str(input_data))
        if image is None:
            raise ImageValidationError(f"无法读取图片文件: {input_data}")
        return image

    if isinstance(input_data, np.ndarray):
        if input_data.ndim == 2:
            image = cv2.cvtColor(input_data, cv2.COLOR_GRAY2BGR)
        elif input_data.ndim == 3 and input_data.shape[2] == 4:
            image = cv2.cvtColor(input_data, cv2.COLOR_RGBA2BGR)
        elif input_data.ndim == 3 and input_data.shape[2] == 3:
            if input_data.dtype == np.float32 or input_data.dtype == np.float64:
                image = (input_data * 255).astype(np.uint8)
            else:
                image = input_data
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image = input_data.copy()
        return image

    if isinstance(input_data, Image.Image):
        image = cv2.cvtColor(np.array(input_data.convert('RGB')), cv2.COLOR_RGB2BGR)
        return image

    if isinstance(input_data, bytes):
        image_array = np.frombuffer(input_data, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ImageValidationError("无法解码图片数据，请确认文件为有效的图片格式。")
        return image

    raise ImageValidationError(f"不支持的输入类型: {type(input_data)}")


def preprocess_for_display(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    max_dim = 1024
    h, w = image_rgb.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        image_rgb = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return image_rgb


def validate_and_load(image_input):
    pil_image = None
    image_data = None

    if isinstance(image_input, (str, Path)):
        validate_file_extension(str(image_input))
        validate_file_size(str(image_input))
        image = read_image(str(image_input))

    elif isinstance(image_input, np.ndarray):
        image = read_image(image_input)

    elif isinstance(image_input, Image.Image):
        size = image.size[0] * image.size[1]
        if size > 50000000:
            raise ImageValidationError(
                f"图片分辨率过大 ({image.size[0]}x{image.size[1]})，"
                f"请上传分辨率较小的图片。"
            )
        pil_image = correct_exif_orientation(image)
        image = read_image(pil_image)

    elif isinstance(image_input, bytes):
        validate_file_size(image_input)
        image = read_image(image_input)

    elif hasattr(image_input, 'read'):
        data = image_input.read()
        if isinstance(data, bytes):
            validate_file_size(data)
            image = read_image(data)
        else:
            raise ImageValidationError(f"无法处理的输入类型: {type(image_input)}")
    else:
        raise ImageValidationError(
            f"不支持的输入类型: {type(image_input)}。请提供图片路径、numpy数组或PIL图片对象。"
        )

    if image is None or image.size == 0:
        raise ImageValidationError("图片加载后为空，请检查图片文件是否损坏。")

    h, w = image.shape[:2]
    if h < 10 or w < 10:
        raise ImageValidationError(f"图片尺寸过小 ({w}x{h})，最小分辨率要求 10x10 像素。")

    return image


def image_to_pil(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image_rgb)


def get_image_info(image):
    h, w = image.shape[:2]
    num_channels = image.shape[2] if len(image.shape) == 3 else 1
    size_bytes = image.nbytes
    aspect_ratio = f"{w}:{h}" if h > 0 else "unknown"
    return {
        "width": w,
        "height": h,
        "channels": num_channels,
        "size_bytes": size_bytes,
        "size_mb": size_bytes / (1024 * 1024),
        "aspect_ratio": aspect_ratio,
        "dtype": str(image.dtype)
    }