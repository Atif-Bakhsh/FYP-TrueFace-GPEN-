# TrueFace Roadmap

TrueFace is an early-stage final-year project. This roadmap prioritizes making
the current nose-inpainting workflow easier to maintain, evaluate, and use.
Timing and scope may change as contributors validate the work.

## Near term

- Modularize `simple_nose_inpaint.py` and `nose_inpainting.py` so they share
  model initialization, nose-mask generation, inpainting, and output logic
  instead of duplicating it.
- Add a real test suite covering mask generation, model loading, and CPU
  fallback behavior.
- Add continuous integration for the checks that can run without downloading
  the large model weights.

## Medium term

- Create reproducible evaluation scripts and documented datasets or protocols
  for measuring reconstruction quality.
- Simplify installation and provide a reliable, verifiable model-download
  flow.
- Verify and document support on Windows, macOS, and Linux, including CPU and
  CUDA-specific limitations.

## Longer term

- Review, reduce, and pin dependencies where appropriate.
- Document privacy, security, and responsible-use considerations for facial
  image processing.
- Establish a sustainable process for issue triage and contribution review.
- Resolve licensing and attribution requirements for the project-specific code
  and the vendored GPEN sources.
