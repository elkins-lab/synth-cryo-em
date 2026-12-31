# synth-cryo-em

[![PyPI version](https://img.shields.io/pypi/v/synth-cryo-em.svg)](https://pypi.org/project/synth-cryo-em/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21075372-blue)](https://doi.org/10.5281/zenodo.21075372)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-cryo-em/blob/main/notebooks/quickstart_cryo_em.ipynb)
[![Documentation](https://img.shields.io/badge/docs-latest-blue)](https://elkins-lab.github.io/synth-cryo-em/)
[![Tests](https://github.com/elkins-lab/synth-cryo-em/actions/workflows/test.yml/badge.svg)](https://github.com/elkins-lab/synth-cryo-em/actions/workflows/test.yml)
[![Downloads](https://static.pepy.tech/badge/synth-cryo-em)](https://pepy.tech/project/synth-cryo-em)
[![Python versions](https://img.shields.io/pypi/pyversions/synth-cryo-em)](https://pypi.org/project/synth-cryo-em/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![codecov](https://codecov.io/gh/elkins-lab/synth-cryo-em/branch/main/graph/badge.svg)](https://codecov.io/gh/elkins-lab/synth-cryo-em)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/type%20checked-mypy-blue)](https://mypy-lang.org/)

A lightweight Pythonic utility to convert atomic models (PDB/CIF) into synthetic 3D Cryo-EM maps with realistic noise, CTF effects and varying resolutions.

![Myoglobin drawn four ways: the atomic model, a 3 Å map, an 8 Å map and a 3 Å map with noise](https://raw.githubusercontent.com/elkins-lab/synth-cryo-em/main/docs/images/myoglobin_maps.png)

*Myoglobin ([PDB 1MBN](https://www.rcsb.org/structure/1MBN)) and three maps made from it with synth-cryo-em.*

## 🌟 Features
- **Voxelize** atomic models with accurate resolution simulation.
- **Simulate Physics:** Apply Contrast Transfer Functions (CTF) and envelope functions.
- **Noise Modeling:** Add adjustable Gaussian noise to simulate low-SNR experimental data.
- **Standard Format:** Export results to MRC files compatible with RELION, ChimeraX, and other tools.

## 🚀 Quick Start

### Installation
```bash
pip install synth-cryo-em
```
Requires Python 3.11 or later.

> **Upgrading from 0.1.3 or earlier?** Those versions saved maps with the X and Z axes swapped. Please regenerate them.

### Basic Generation
```bash
synth-cryo-em structure.pdb output.mrc --resolution 4.0
```

### Realistic Simulation
```bash
synth-cryo-em structure.pdb output.mrc --resolution 3.5 --apply-physics --snr 5
```

## 📚 Tutorials
Explore the project's functionality interactively via our Jupyter notebooks:

- **Interactive Physics & Visualization**: Explore how resolution, noise (SNR), and CTF effects change the visual features of a map in 3D.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-cryo-em/blob/main/notebooks/visual_tutorial.ipynb)
- **Core API Walkthrough**: A step-by-step guide to using the Python API for custom workflows.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-cryo-em/blob/main/notebooks/interactive_tutorial.ipynb)

## 📖 Documentation
For detailed guides and API reference, visit the [Documentation Site](https://elkins-lab.github.io/synth-cryo-em/).

## 🛠️ Development
To install for development and documentation:
```bash
pip install -e ".[test,docs]"
```

Run tests:
```bash
pytest tests/
```

Build docs locally:
```bash
mkdocs serve
```

## Related Projects

This library is part of the **synth-pdb ecosystem**:

- [synth-pdb](https://github.com/elkins-lab/synth-pdb) — Core protein structure generator
- [synth-nmr](https://github.com/elkins-lab/synth-nmr) — NMR observables simulator
- [synth-saxs](https://github.com/elkins-lab/synth-saxs) — SAXS profile simulator
- [synth-dynamics](https://github.com/elkins-lab/synth-dynamics) — ANM/Langevin dynamics engine
- [diff-biophys](https://github.com/elkins-lab/diff-biophys) — Differentiable JAX biophysics kernels

## Contributing

Contributions are welcome! Please open an issue or pull request on [GitHub](https://github.com/elkins-lab/synth-cryo-em). Run `pre-commit run --all-files` before submitting.

## License

MIT License — see [LICENSE](LICENSE) for details.

## Citation

```bibtex
@software{synth_cryo_em,
  author  = {Elkins, George},
  title   = {synth-cryo-em: Synthetic cryo-EM map generation from atomic models},
  year    = {2026},
  url     = {https://github.com/elkins-lab/synth-cryo-em},
  version = {0.2.0},
  doi     = {10.5281/zenodo.21075372}
}
```

This DOI covers all versions and points to the latest. To cite the exact version you used, choose it on the [Zenodo page](https://doi.org/10.5281/zenodo.21075372).
