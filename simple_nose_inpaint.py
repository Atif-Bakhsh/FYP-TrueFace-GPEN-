#!/usr/bin/env python3
'''
Simple nose inpainting on one example image.
Usage: python simple_nose_inpaint.py
'''
import os
import sys
import cv2
import numpy as np
import torch

from trueface_utils import fill_mask, missing_weights, nose_mask_from_classes, resolve_device

# GPEN loads its files relative to its own directory
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'GPEN'))
sys.path.insert(0, os.getcwd())

# Import GPEN modules
import __init_paths
from face_parse.face_parsing import FaceParse
from face_model.face_gan import FaceGAN

def main():
    # Configuration
    IMAGE_PATH = 'examples/ffhq-10/00013.png'
    OUTPUT_DIR = 'examples/nose-inpainting-results'
    MODEL_NAME = 'GPEN-Inpainting-1024'
    MODEL_SIZE = 1024
    DEVICE = resolve_device()

    print(f"Using device: {DEVICE}")
    print(f"Processing image: {IMAGE_PATH}")

    missing = missing_weights('weights', (MODEL_NAME, 'ParseNet-latest'))
    if missing:
        sys.exit('Missing model weights in GPEN/weights: ' + ', '.join(missing) + '. See the README.')

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Initialize models
    print("\n[1/6] Initializing Face Parser...")
    face_parser = FaceParse(base_dir='./', device=DEVICE)

    print("[2/6] Initializing GPEN Inpainting Model...")
    face_gan = FaceGAN(
        base_dir='./',
        in_size=MODEL_SIZE,
        out_size=MODEL_SIZE,
        model=MODEL_NAME,
        channel_multiplier=2,
        narrow=1,
        device=DEVICE
    )

    # Load image
    print(f"[3/6] Loading image...")
    img = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Error: Could not load image from {IMAGE_PATH}")

    print(f"    Image shape: {img.shape}")

    # Resize to model size
    img_resized = cv2.resize(img, (MODEL_SIZE, MODEL_SIZE))

    # Parse face to detect nose
    print("[4/6] Detecting nose region...")
    img_for_parse = cv2.resize(img_resized, (512, 512))
    img_rgb_parse = img_for_parse[..., ::-1]  # BGR to RGB
    img_normalized = img_rgb_parse / 255. * 2 - 1
    img_tensor = torch.from_numpy(img_normalized.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    img_tensor = img_tensor.float()

    # Get face parsing mask
    with torch.no_grad():
        pred_mask, _ = face_parser.faceparse(img_tensor)
        parsed_mask = pred_mask.argmax(dim=1).squeeze().cpu().numpy()

    nose_mask_resized = nose_mask_from_classes(parsed_mask, (MODEL_SIZE, MODEL_SIZE))

    print(f"    Nose pixels detected: {np.sum(nose_mask_resized > 0)}")

    # Create masked image (white out the nose)
    print("[5/6] Creating masked image...")
    masked_img = fill_mask(img_resized, nose_mask_resized)

    # Run GPEN inpainting
    print("[6/6] Running GPEN inpainting to reconstruct nose...")
    print("    This may take a moment...")
    with torch.no_grad():
        inpainted_img = face_gan.process(masked_img)

    print("    Inpainting complete!")

    # Save results
    print(f"\nSaving results to {OUTPUT_DIR}/...")
    cv2.imwrite(f'{OUTPUT_DIR}/01_original.png', img_resized)
    cv2.imwrite(f'{OUTPUT_DIR}/02_nose_mask.png', cv2.cvtColor(nose_mask_resized, cv2.COLOR_GRAY2BGR))
    cv2.imwrite(f'{OUTPUT_DIR}/03_masked_image.png', masked_img)
    cv2.imwrite(f'{OUTPUT_DIR}/04_inpainted_result.png', inpainted_img)

    # Create and save comparisons
    comparison_all = np.hstack([
        img_resized,
        cv2.cvtColor(nose_mask_resized, cv2.COLOR_GRAY2BGR),
        masked_img,
        inpainted_img
    ])
    cv2.imwrite(f'{OUTPUT_DIR}/comparison_all.png', comparison_all)

    comparison_final = np.hstack([img_resized, inpainted_img])
    cv2.imwrite(f'{OUTPUT_DIR}/comparison_original_vs_inpainted.png', comparison_final)

    print("\nResults saved:")
    print(f"  ✓ {OUTPUT_DIR}/01_original.png")
    print(f"  ✓ {OUTPUT_DIR}/02_nose_mask.png")
    print(f"  ✓ {OUTPUT_DIR}/03_masked_image.png")
    print(f"  ✓ {OUTPUT_DIR}/04_inpainted_result.png")
    print(f"  ✓ {OUTPUT_DIR}/comparison_all.png")
    print(f"  ✓ {OUTPUT_DIR}/comparison_original_vs_inpainted.png")

    print("\n✅ Nose inpainting completed successfully!")

if __name__ == '__main__':
    main()
