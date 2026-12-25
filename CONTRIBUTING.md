# Contributing to TrueFace

Thank you for helping improve TrueFace. This repository combines a small,
project-specific nose-inpainting layer with a vendored copy of GPEN, so please
check the project boundaries below before opening a pull request.

## Set up the project

1. Clone the repository and enter it:

   ```bash
   git clone https://github.com/Atif-Bakhsh/FYP-TrueFace-GPEN-.git
   cd FYP-TrueFace-GPEN-
   ```

2. Create and activate a Python 3.8+ virtual environment.

3. Install the project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the three model files listed in the
   [README's model-weights section](README.md#step-3-download-model-weights) and place
   them in `GPEN/weights/`.

The weights total about 480 MB and are deliberately not stored in Git. The
inpainting pipeline cannot run without them.

## Understand the project layout

The TrueFace-specific implementation is concentrated in these files:

- `simple_nose_inpaint.py` provides the fixed-input quick-start workflow.
- `nose_inpainting.py` provides face detection, alignment, inpainting, and a
  command-line interface.
- `trueface_utils.py` holds the mask, blending, device and weight-file helpers
  that both scripts use.
- `nose_inpainting_notebook.ipynb` presents the workflow interactively.

Changes to TrueFace's nose masking or user-facing workflow generally belong in
these files.

`GPEN/` is a vendored copy of
[yangxy/GPEN](https://github.com/yangxy/GPEN), the implementation associated
with the CVPR 2021 GPEN work from Alibaba DAMO Academy. Avoid broad formatting
or refactoring changes inside this directory because they make upstream
comparison difficult. The vendored tree is not pristine:
`GPEN/demo.py` changes the default `--outdir` at line 87 to
`examples/nose-inpainting-results`.

## Test a change

Run the tests, which need no model weights. CI runs the same ones:

```bash
pip install pytest
python -m pytest tests
```

They do not run the models, so be explicit about what else you verified in your
pull request. For an end-to-end check with the weights in place, run:

```bash
python simple_nose_inpaint.py
```

The script uses an image from `GPEN/examples/ffhq-10/`. You can update its
`IMAGE_PATH` constant to exercise other images in that directory. Inspect all
six generated files in `GPEN/examples/nose-inpainting-results/`:

1. `01_original.png`
2. `02_nose_mask.png`
3. `03_masked_image.png`
4. `04_inpainted_result.png`
5. `comparison_all.png`
6. `comparison_original_vs_inpainted.png`

Check that the mask covers the nose without unnecessarily obscuring nearby
features and that the reconstructed result blends plausibly with the face.
This is a manual visual check, not a substitute for the test suite planned in
[ROADMAP.md](ROADMAP.md).

## Code style

- Follow PEP 8 for Python changes.
- Prefer descriptive function, variable, and option names.
- Add docstrings to public functions and classes.
- Keep project-specific changes outside `GPEN/` unless modifying the vendored
  implementation is necessary.

## Report a bug

Use the repository's
[issue chooser](https://github.com/Atif-Bakhsh/FYP-TrueFace-GPEN-/issues/new/choose)
and select **Bug report**. Include reproducible steps, the expected and actual
behavior, your operating system, Python and PyTorch versions, and whether the
run used CPU or CUDA. Also confirm that all three weight files are present in
`GPEN/weights/`; missing or misplaced weights are a common setup failure.

## Submit a pull request

Keep each pull request focused, link any related issue, and describe the manual
verification you performed. Complete the pull request checklist, including the
vendored-code item when a change touches `GPEN/`.
