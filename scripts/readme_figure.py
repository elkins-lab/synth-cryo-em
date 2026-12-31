"""Draw the picture at the top of the README.

Needs two packages that synth-cryo-em itself does not: pip install pyvista matplotlib
Usage: python scripts/readme_figure.py 1mbn.pdb docs/images/myoglobin_maps.png
The structure is https://files.rcsb.org/download/1MBN.pdb
"""

import sys
from typing import Any

import gemmi
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pyvista as pv
from PIL import Image

from synth_cryo_em.core import add_noise, generate_density_map, molecular_mask

BLUE, ORANGE, INK, MUTED = "#6da7ec", "#eb6834", "#0b0b0b", "#52514e"
SPACING = 0.8  # Angstroms
SNR = 5.0

Array = npt.NDArray[Any]
Vector = tuple[float, float, float]


def surface(data: Array, origin: Vector, spacing: Vector, level: float) -> Any:
    """Contour a map, drawn in the coordinates of the atomic model."""
    grid = pv.ImageData(dimensions=data.shape, spacing=spacing, origin=origin)
    grid["density"] = np.asarray(data, dtype=np.float32).ravel(order="F")
    return grid.contour([level], scalars="density").compute_normals(auto_orient_normals=True)


def make_map(path: str, resolution: float) -> tuple[Array, Vector, Vector]:
    grid, origin = generate_density_map(path, resolution, grid_spacing=SPACING, margin=8.0)
    return np.array(grid, dtype=np.float64), tuple(origin), tuple(grid.spacing)


def level_for(data: Array, fraction: float) -> float:
    """Contour level that encloses the given fraction of the density."""
    return float(data[molecular_mask(data, fraction)].min())


def model_meshes(path: str) -> tuple[Array, Any, Any]:
    """Backbone as a smooth tube, heme group as sticks."""
    chain = gemmi.read_structure(path)[0][0]
    ca = np.array([r["CA"][0].pos.tolist() for r in chain if r.find_atom("CA", "*")])
    heme = np.array([a.pos.tolist() for r in chain if r.name == "HEM" for a in r])
    # 2.2 A links bonded atoms, including iron to nitrogen
    dist = np.linalg.norm(heme[:, None] - heme[None], axis=-1)
    sticks = pv.MultiBlock(
        [
            pv.Tube(pointa=heme[i], pointb=heme[j], radius=0.4)
            for i, j in np.argwhere(np.triu(dist < 2.2, 1))
        ]
    )
    return ca, pv.Spline(ca, 3000).tube(radius=0.75, n_sides=24), sticks


def render(meshes: list[tuple[Any, str]], center: Array, axes: Array, height: float) -> Any:
    plotter = pv.Plotter(off_screen=True, window_size=(1000, 1000))
    plotter.set_background("white")
    for mesh, color in meshes:
        plotter.add_mesh(
            mesh, color=color, smooth_shading=True, ambient=0.3, diffuse=0.8, specular=0.2
        )
    plotter.enable_parallel_projection()
    plotter.camera.focal_point = center
    plotter.camera.position = center + 200 * axes[2]
    plotter.camera.up = axes[1]
    plotter.camera.parallel_scale = height / 2
    plotter.reset_camera_clipping_range()
    plotter.enable_ssao(radius=6, bias=0.3, kernel_size=128)
    plotter.enable_anti_aliasing("ssaa")
    image = plotter.screenshot(return_img=True)
    plotter.close()
    return image


def main(path: str, output: str) -> None:
    ca, tube, heme = model_meshes(path)
    center = ca.mean(axis=0)
    axes = np.linalg.svd(ca - center, full_matrices=False)[2]
    axes[2] = np.cross(axes[0], axes[1])

    fine, origin, spacing = make_map(path, 3.0)
    coarse, coarse_origin, coarse_spacing = make_map(path, 8.0)
    noisy = add_noise(fine, SNR, molecular_mask(fine), np.random.default_rng(0))
    level = level_for(fine, 0.5)
    # A tighter contour separates the helices at low resolution
    coarse_level = level_for(coarse, 0.3)

    panels = [
        ("Atomic model", "myoglobin, PDB 1MBN", [(tube, BLUE), (heme, ORANGE)]),
        ("3 Å map", "side chains visible", [(surface(fine, origin, spacing, level), BLUE)]),
        (
            "8 Å map",
            "helices look like rods",
            [(surface(coarse, coarse_origin, coarse_spacing, coarse_level), BLUE)],
        ),
        (
            "3 Å map with noise",
            f"signal-to-noise ratio {SNR:g}",
            [(surface(noisy, origin, spacing, level), BLUE)],
        ),
    ]
    fig, panes = plt.subplots(1, 4, figsize=(12, 3.75), dpi=150, facecolor="white")
    for pane, (title, note, meshes) in zip(panes, panels, strict=True):
        pane.imshow(render(meshes, center, axes, height=50))
        pane.axis("off")
        text = {"transform": pane.transAxes, "ha": "center", "va": "baseline"}
        pane.text(0.5, -0.09, title, fontsize=15, color=INK, weight="bold", **text)
        pane.text(0.5, -0.18, note, fontsize=12, color=MUTED, **text)
    fig.subplots_adjust(left=0.005, right=0.995, top=1.0, bottom=0.2, wspace=0.02)
    fig.savefig(output, facecolor="white")
    # A 256-color palette keeps the file small
    Image.open(output).convert("RGB").quantize(256).save(output, optimize=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
