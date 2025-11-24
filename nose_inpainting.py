'''
Nose Inpainting Script
This script inpaints/reconstructs the nose region of a face image using GPEN
'''
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

# Change to GPEN directory and setup paths
gpen_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'GPEN')
os.chdir(gpen_dir)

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

    def create_nose_mask(self, img, dilate_kernel_size=15):
        """
        Create a mask for the nose region using face parsing

        Args:
            img: Input face image (BGR format)
            dilate_kernel_size: Kernel size for dilation to expand nose mask

        Returns:
            mask: Binary mask where nose region is white (255)
        """
        # Parse the face to get segmentation
        parsed = self.faceparser.process(img)[0]

        # Create nose mask (class 2 is nose in the face parser)
        # According to face_parsing.py:
        # 0: 'background' 1: 'skin' 2: 'nose'
        nose_mask = np.zeros_like(parsed, dtype=np.uint8)
        nose_mask[parsed == 255] = 255  # The parser maps nose to 255 based on MASK_COLORMAP

        # Actually, let's extract the nose directly from the prediction
        # We need to get the raw prediction and extract class 2 (nose)
        return nose_mask

    def create_nose_mask_from_tensor(self, img):
        """
        Create nose mask by directly accessing the face parser's raw output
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

        # Extract nose region (class 2)
        nose_mask = np.zeros_like(mask, dtype=np.uint8)
        nose_mask[mask == 2] = 255

        # Dilate the mask slightly to ensure we cover the whole nose
        kernel = np.ones((15, 15), np.uint8)
        nose_mask = cv2.dilate(nose_mask, kernel, iterations=2)

        # Resize back to original size
        nose_mask = cv2.resize(nose_mask, (img.shape[1], img.shape[0]))

        return nose_mask

    def apply_mask_to_image(self, img, mask, color=(255, 255, 255)):
        """
        Apply mask to image by filling the masked region with a color

        Args:
            img: Input image (BGR)
            mask: Binary mask
            color: Color to fill (default white)

        Returns:
            Masked image
        """
        result = img.copy()
        result[mask > 0] = color
        return result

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
            nose_mask = self.create_nose_mask_from_tensor(img)

            # Apply mask to create input with white nose
            masked_img = self.apply_mask_to_image(img, nose_mask)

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
            nose_mask = self.create_nose_mask_from_tensor(aligned_face)

            # Apply mask
            masked_face = self.apply_mask_to_image(aligned_face, nose_mask)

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
            mask_full = mask_full[:, :, np.newaxis] / 255.0
            result = (result * mask_full + img * (1 - mask_full)).astype(np.uint8)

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
    parser.add_argument('--device', type=str, default='cuda', help='Device: cuda or cpu')
    parser.add_argument('--aligned', action='store_true', help='Input is already aligned face')
    parser.add_argument('--no-viz', action='store_true', help='Disable visualization')

    args = parser.parse_args()

    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        return

    # Initialize nose inpainting
    nose_inpainter = NoseInpainting(
        base_dir='./',
        in_size=args.size,
        model=args.model,
        device=args.device
    )

    # Process image
    try:
        result = nose_inpainter.inpaint_nose(
            args.input,
            output_path=args.output,
            aligned=args.aligned,
            visualize=not args.no_viz
        )
        print("Nose inpainting completed successfully!")
    except Exception as e:
        print(f"Error during inpainting: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
