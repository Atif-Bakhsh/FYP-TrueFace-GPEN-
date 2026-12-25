"""Helpers shared by the TrueFace scripts. None of them need the model weights."""
import os

import cv2
import numpy as np

NOSE_CLASS = 2  # ParseNet label for the nose, see GPEN/face_parse/face_parsing.py
WEIGHTS = ('GPEN-Inpainting-1024', 'ParseNet-latest', 'RetinaFace-R50')


def resolve_device(requested='auto', cuda_available=None):
    """Return 'cuda' or 'cpu', falling back to the CPU when CUDA is missing."""
    if cuda_available is None:
        import torch
        cuda_available = torch.cuda.is_available()
    if requested == 'cpu':
        return 'cpu'
    if cuda_available:
        return 'cuda'
    if requested == 'cuda':
        print('CUDA is not available, using the CPU instead.')
    return 'cpu'


def missing_weights(weights_dir, names=WEIGHTS):
    """List the weight files that still have to be downloaded."""
    return [n + '.pth' for n in names if not os.path.isfile(os.path.join(weights_dir, n + '.pth'))]


def nose_mask_from_classes(classes, size, dilate_kernel_size=15):
    """Turn a ParseNet class map into a 0/255 nose mask of `size` (width, height).

    The mask is dilated so that it covers the whole nose. Raises ValueError when
    the class map has no nose, because inpainting would then change nothing.
    """
    mask = np.where(classes == NOSE_CLASS, 255, 0).astype(np.uint8)
    if not mask.any():
        raise ValueError('No nose region was detected in this face.')
    kernel = np.ones((dilate_kernel_size, dilate_kernel_size), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    return cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)


def fill_mask(img, mask, color=(255, 255, 255)):
    """Return a copy of `img` with the masked pixels painted in `color`."""
    result = img.copy()
    result[mask > 0] = color
    return result


def blend(original, inpainted, mask):
    """Keep `original` outside the mask and `inpainted` inside it."""
    alpha = (mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
    return np.rint(inpainted * alpha + original * (1 - alpha)).astype(np.uint8)
