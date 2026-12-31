# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.4] - Unreleased

**Maps written by earlier versions have their X and Z axes swapped and should be regenerated.**

### Fixed
- `save_mrc` and the CLI wrote X and Z swapped, so maps did not overlay their model and had
  inverted handedness. Arrays are now transposed to MRC order on writing.
- `--bfactors` / `use_bfactors=True` ignored the target resolution. Atomic B-factors are now
  added to the resolution blur.
- Anisotropic B-factors were still applied when atomic B-factors were disabled.
- Multi-model files produced a box sized for all models although only the first is drawn.
- `synth-cryo-em-validate` accepted maps with different or missing voxel sizes. It now
  reports an error.
- The electron wavelength used a rounded constant, about 0.03% too small.
- Python 3.9 and 3.10 were not covered by CI, and the package failed to import on 3.9.
  Python 3.11 or later is now required.
- NumPy 2.3.2 or later is now required on Python 3.14. Older versions do not support it and
  can silently overwrite arrays, which gave wrong correlations.

### Changed
- `save_mrc` takes `axis_order`, which defaults to `"xyz"` (Gemmi grids). Pass
  `axis_order="zyx"` for arrays already in MRC order, such as those read with mrcfile.
- `--snr` is now defined within the molecule instead of the whole box, so noise no longer
  depends on padding. The same value gives stronger noise than before.

### Added
- `add_noise` (with an optional random generator) and `molecular_mask`.
- Tests against an analytic CTF, known atom positions and the experimental map EMD-9943.
- The MIT `LICENSE` file.

## [0.1.3] - 2026-06-30

### Added
- Added CLI tests (`test_cli.py`) achieving near 100% test coverage for `cli.py`.
- Added Map Validation tests (`test_validate.py`) to verify FSC and CCC computations.
- Added tests for `compute_ccc()` zero-variance edge cases in `test_core.py`.
- Added documentation for the `synth-cryo-em-validate` tool in `usage.md`.
- Added `__init__.py` to make the codebase a standard Python package, exposing main API functions and `__version__`.
- Added robust type hints (e.g. `-> tuple[np.ndarray, np.ndarray]`) across `core.py`.

### Fixed
- Fixed a bug in `validate.py` that caused a `ValueError` crash when evaluating very small or flat signal density maps (enforced a minimum step size in the loop).
- Fixed `mkdocs` build warnings (`griffe` missing type annotations) by providing correct function signatures.

### Changed
- Standardized all Python docstrings in `core.py`, `cli.py`, and `validate.py` to use Google-style docstrings.
- Updated `api.md` so that the validation module is properly rendered in MKDocs.

## [0.1.2] - 2026-06-07

### Changed
- Maintenance release: General updates, dependency pins, and CI/CD workflow improvements.

## [0.1.0] - Initial Release
- Initial release of the `synth-cryo-em` utility.
