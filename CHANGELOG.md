# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Replaced four dead model download links. Three files are needed, not four.
- `nose_inpainting.py` accepts paths relative to the current folder and falls
  back to the CPU when CUDA is missing.
- Both scripts stop with a clear message when weights, an input image, a face,
  or a nose are missing, instead of printing an error and exiting normally.

### Added

- `trueface_utils.py`, shared by both scripts, with tests and a CI workflow.

## [0.1.0] - 2026-07-20

### Added

- Nose-region detection using ParseNet class 2, with mask dilation for complete
  coverage.
- GPEN-based reconstruction of masked nose regions.
- A quick-start script, configurable command-line interface, and Jupyter
  notebook workflow.
- CPU and CUDA execution options.
- Setup, usage, troubleshooting, contribution, and roadmap documentation.

[0.1.0]: https://github.com/Atif-Bakhsh/FYP-TrueFace-GPEN-/releases/tag/v0.1.0
