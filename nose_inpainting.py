'''
Nose Inpainting Script
This script inpaints/reconstructs the nose region of a face image using GPEN
'''
import os
import sys
import cv2
import numpy as np
import torch

from trueface_utils import blend, fill_mask, missing_weights, nose_mask_from_classes, resolve_device

# Remember where the command was run: GPEN needs its own working directory
START_DIR = os.getcwd()

# Change to GPEN directory and setup paths
gpen_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'GPEN')
os.chdir(gpen_dir)
sys.path.insert(0, gpen_dir)

# Import the path initializer
import __init_paths

# Now import GPEN modules
from face_parse.face_parsing import FaceParse
from face_model.face_gan import FaceGAN
from face_detect.retinaface_detection import RetinaFaceDetection
from align_faces import warp_and_crop_face, get_reference_facial_points


class NoseInpainting:
    def __init__(self, base_dir='./', in_size=1024, model='GPEN-Inpainting-1024', device='cuda'):
        """
        Initialize the nose inpainting model

        Args:
            base_dir: Path to GPEN directory
            in_size: Input size for the model (1024 recommended for inpainting)
            model: Model name (GPEN-Inpainting-1024)
            device: 'cuda' or 'cpu'
        """
        self.base_dir = base_dir
        self.in_size = in_size
        self.device = device

        # Initialize face parser to detect nose
        self.faceparser = FaceParse(base_dir=base_dir, device=device)

        # Initialize face detector
        self.facedetector = RetinaFaceDetection(base_dir, device)

        # Initialize GPEN inpainting model
        self.facegan = FaceGAN(
            base_dir=base_dir,
            in_size=in_size,
            out_size=in_size,
            model=model,
            channel_multiplier=2,
            narrow=1,
            device=device
        )

        # Get reference points for face alignment
        default_square = True
        inner_padding_factor = 0.25
        outer_padding = (0, 0)
        self.reference_5pts = get_reference_facial_points(
            (self.in_size, self.in_size), inner_padding_factor, outer_padding, default_square
        )

        print(f"Nose Inpainting initialized with model: {model}")
        print(f"Device: {device}")

    def create_nose_mask(self, img):
        """
        Create a nose mask from the face parser's class map
        """
        # Resize and convert to tensor
        img_resized = cv2.resize(img, (512, 512))
        img_rgb = img_resized[..., ::-1]  # BGR to RGB
        img_normalized = img_rgb / 255. * 2 - 1
        img_tensor = torch.from_numpy(img_normalized.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        img_tensor = img_tensor.float()

        # Get raw prediction
        with torch.no_grad():
            pred_mask, _ = self.faceparser.faceparse(img_tensor)
            # Get argmax to get class indices
            mask = pred_mask.argmax(dim=1).squeeze().cpu().numpy()

        return nose_mask_from_classes(mask, (img.shape[1], img.shape[0]))

    def inpaint_nose(self, img_path, output_path=None, aligned=False, visualize=True):
        """
        Inpaint the nose region of a face image

        Args:
            img_path: Path to input image
            output_path: Path to save output (if None, auto-generated)
            aligned: Whether the input face is already aligned
            visualize: Whether to create visualization with comparison

        Returns:
            result_img: Inpainted image
        """
        # Read image
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {img_path}")

        print(f"Processing image: {img_path}")
        print(f"Image shape: {img.shape}")

        if aligned:
            # If already aligned, directly process
            print("Processing aligned face...")

            # Create nose mask
            print("Creating nose mask...")
            nose_mask = self.create_nose_mask(img)

            # Apply mask to create input with white nose
            masked_img = fill_mask(img, nose_mask)

            # Resize to model input size
            masked_img_resized = cv2.resize(masked_img, (self.in_size, self.in_size))

            # Inpaint using GPEN
            print("Running GPEN inpainting...")
            result = self.facegan.process(masked_img_resized)

            # Resize result back to original size if needed
            if result.shape[:2] != img.shape[:2]:
                result = cv2.resize(result, (img.shape[1], img.shape[0]))

        else:
            # Detect face, align, then inpaint
            print("Detecting and aligning face...")
            facebs, landms = self.facedetector.detect(img)

            if len(facebs) == 0:
                raise ValueError("No face detected in the image!")

            # Use the first detected face
            faceb = facebs[0]
            facial5points = np.reshape(landms[0], (2, 5))

            # Align face
            aligned_face, tfm_inv = warp_and_crop_face(
                img, facial5points,
                reference_pts=self.reference_5pts,
                crop_size=(self.in_size, self.in_size)
            )

            # Create nose mask on aligned face
            print("Creating nose mask...")
            nose_mask = self.create_nose_mask(aligned_face)

            # Apply mask
            masked_face = fill_mask(aligned_face, nose_mask)

            # Inpaint
            print("Running GPEN inpainting...")
            inpainted_face = self.facegan.process(masked_face)

            # Warp back to original image
            height, width = img.shape[:2]
            result = cv2.warpAffine(inpainted_face, tfm_inv, (width, height), flags=3)

            # Blend with original
            mask_full = cv2.warpAffine(
                cv2.resize(nose_mask, (self.in_size, self.in_size)),
                tfm_inv, (width, height), flags=3
            )
            result = blend(img, result, mask_full)

        # Save results
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            output_dir = os.path.join(os.path.dirname(img_path), 'inpainted')
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"{base_name}_nose_inpainted.png")

        # Create visualization
        if visualize:
            # For aligned faces
            if aligned:
                nose_mask_vis = cv2.cvtColor(nose_mask, cv2.COLOR_GRAY2BGR)
                masked_img_display = masked_img if masked_img.shape == img.shape else cv2.resize(masked_img, (img.shape[1], img.shape[0]))

                # Create comparison
                comparison = np.hstack([
                    img,
                    nose_mask_vis,
                    masked_img_display,
                    result
                ])

                # Save comparison
                comp_path = output_path.replace('.png', '_comparison.png')
                cv2.imwrite(comp_path, comparison)
                print(f"Comparison saved to: {comp_path}")

        cv2.imwrite(output_path, result)
        print(f"Result saved to: {output_path}")

        return result


def main():
    """
    Main function to run nose inpainting
    """
    import argparse

    parser = argparse.ArgumentParser(description='Inpaint nose region in face images')
    parser.add_argument('--input', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, default=None, help='Output image path')
    parser.add_argument('--model', type=str, default='GPEN-Inpainting-1024', help='GPEN model name')
    parser.add_argument('--size', type=int, default=1024, help='Model input size')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'],
                        help='Device to use, falls back to the CPU without CUDA')
    parser.add_argument('--aligned', action='store_true', help='Input is already aligned face')
    parser.add_argument('--no-viz', action='store_true', help='Disable visualization')

    args = parser.parse_args()

    # Relative paths are relative to where the command was run, not to GPEN/
    input_path = os.path.join(START_DIR, args.input)
    output_path = os.path.join(START_DIR, args.output) if args.output else None
    if not os.path.isfile(input_path):
        sys.exit(f"Error: Input file not found: {input_path}")

    missing = missing_weights('weights', (args.model, 'ParseNet-latest', 'RetinaFace-R50'))
    if missing:
        sys.exit('Missing model weights in GPEN/weights: ' + ', '.join(missing) + '. See the README.')

    # Initialize nose inpainting
    nose_inpainter = NoseInpainting(
        base_dir='./',
        in_size=args.size,
        model=args.model,
        device=resolve_device(args.device)
    )

    try:
        nose_inpainter.inpaint_nose(
            input_path,
            output_path=output_path,
            aligned=args.aligned,
            visualize=not args.no_viz
        )
    except ValueError as e:
        sys.exit(f"Error: {e}")
    print("Nose inpainting completed successfully!")


if __name__ == '__main__':
    main()
