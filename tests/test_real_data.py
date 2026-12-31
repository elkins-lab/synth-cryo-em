"""Validation of a synthetic map against an experimental one (6K7V / EMD-9943, 3.7 A)."""

import gzip
import http.client
import os
import time
import urllib.request
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from synth_cryo_em.core import compute_ccc, generate_density_map, save_mrc

PDB_URL = "https://files.rcsb.org/download/6k7v.pdb"
MAP_URL = "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-9943/map/emd_9943.map.gz"


def download(url: str) -> bytes:
    """Fetch a URL, skipping when offline unless SYNTH_CRYO_EM_REQUIRE_NETWORK is set."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return bytes(response.read())
        except (OSError, http.client.HTTPException) as e:  # includes truncated downloads
            error = e
            time.sleep(attempt)
    message = f"Could not download {url}: {error}"
    if os.environ.get("SYNTH_CRYO_EM_REQUIRE_NETWORK"):
        pytest.fail(message)
    pytest.skip(message)


def test_synthetic_map_matches_experimental_map(tmp_path: Path) -> None:
    pdb = tmp_path / "6k7v.pdb"
    pdb.write_bytes(download(PDB_URL))
    exp_path = tmp_path / "exp.map"
    exp_path.write_bytes(gzip.decompress(download(MAP_URL)))

    with mrcfile.open(exp_path) as mrc:
        exp = mrc.data.copy()
        exp_voxel = np.array([mrc.voxel_size[c] for c in "xyz"])
        exp_start = np.array([mrc.header[f"n{c}start"] for c in "xyz"])

    grid, origin = generate_density_map(str(pdb), 3.7, grid_spacing=float(exp_voxel[0]))
    uc = grid.unit_cell
    voxel = (uc.a / grid.nu, uc.b / grid.nv, uc.c / grid.nw)
    syn_path = tmp_path / "syn.mrc"
    save_mrc(np.array(grid), str(syn_path), origin=origin, spacing=voxel)

    # Resample the experimental map at the synthetic voxels, located via the saved header
    with mrcfile.open(syn_path) as mrc:
        syn = mrc.data.copy()
        syn_origin = np.array([mrc.header.origin[c] for c in "xyz"])
        syn_voxel = np.array([mrc.voxel_size[c] for c in "xyz"])
    z, y, x = np.indices(syn.shape)
    index = [
        (i * syn_voxel[a] + syn_origin[a]) / exp_voxel[a] - exp_start[a]
        for a, i in enumerate((x, y, z))
    ]
    resampled = map_coordinates(exp, index[::-1], order=1, cval=0.0)

    # About 0.61 when aligned, 0.27 when mirrored or with x and z swapped
    assert compute_ccc(syn, resampled) > 0.5
    assert compute_ccc(syn[:, :, ::-1], resampled) < 0.4
