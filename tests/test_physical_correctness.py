"""Checks against independently known answers, so wrong physics or geometry fails."""

from pathlib import Path

import gemmi
import mrcfile
import numpy as np
import pytest
from click.testing import CliRunner

from synth_cryo_em.cli import main as generate_cli
from synth_cryo_em.core import (
    add_noise,
    apply_ctf,
    compute_ccc,
    generate_density_map,
    molecular_mask,
    save_mrc,
)
from synth_cryo_em.validate import main as validate_cli

# Different extents, offsets and spacings on every axis, so any axis mix-up shows.
ATOMS = [(5.0, -20.0, 50.0), (45.0, -20.0, 50.0), (25.0, -5.0, 50.0), (5.0, -20.0, 57.0)]


def write_pdb(
    path: Path,
    atoms: list[tuple[float, float, float]],
    b_factors: list[float] | None = None,
    aniso: tuple[float, ...] | None = None,
    separate_models: bool = False,
) -> str:
    st = gemmi.Structure()
    for i, pos in enumerate(atoms):
        if i == 0 or separate_models:
            st.add_model(gemmi.Model(i + 1))
            st[-1].add_chain(gemmi.Chain("A"))
        atom = gemmi.Atom()
        atom.name = "CA"
        atom.element = gemmi.Element("C")
        atom.pos = gemmi.Position(*pos)
        atom.b_iso = b_factors[i] if b_factors else 20.0
        if aniso:
            atom.aniso = gemmi.SMat33f(*aniso)
        res = gemmi.Residue()
        res.name = "ALA"
        res.seqid = gemmi.SeqId(str(i + 1))
        res.add_atom(atom)
        st[-1]["A"].add_residue(res)
    st.write_pdb(str(path))
    return str(path)


def voxel_size(grid: gemmi.FloatGrid) -> tuple[float, float, float]:
    uc = grid.unit_cell
    return (uc.a / grid.nu, uc.b / grid.nv, uc.c / grid.nw)


def sample_file(path: Path, points: list[tuple[float, float, float]]) -> np.ndarray:
    """Nearest-voxel density at real-space points, using only the MRC header geometry."""
    with mrcfile.open(path) as mrc:
        origin = np.array([mrc.header.origin[c] for c in "xyz"])
        voxel = np.array([mrc.voxel_size[c] for c in "xyz"])
        idx = np.rint((np.array(points) - origin) / voxel).astype(int)
        return np.array([mrc.data[z, y, x] for x, y, z in idx])


def test_cli_map_has_density_on_every_atom(tmp_path: Path) -> None:
    pdb = write_pdb(tmp_path / "in.pdb", ATOMS)
    out = tmp_path / "out.mrc"
    result = CliRunner().invoke(generate_cli, [pdb, str(out), "-r", "3", "-s", "0.5"])
    assert result.exit_code == 0, result.output
    with mrcfile.open(out) as mrc:
        peak = mrc.data.max()
    assert np.all(sample_file(out, ATOMS) > 0.7 * peak)


@pytest.mark.parametrize("axis_order", ["xyz", "zyx"])
def test_save_mrc_axis_order(tmp_path: Path, axis_order: str) -> None:
    data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    out = tmp_path / "m.mrc"
    save_mrc(data, str(out), spacing=(1.0, 2.0, 3.0), axis_order=axis_order)
    expected = data.transpose(2, 1, 0) if axis_order == "xyz" else data
    with mrcfile.open(out) as mrc:
        np.testing.assert_array_equal(mrc.data, expected)
        assert (mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z) == (1.0, 2.0, 3.0)


def test_save_mrc_rejects_unknown_axis_order(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="axis_order"):
        save_mrc(np.zeros((2, 2, 2)), str(tmp_path / "m.mrc"), axis_order="yxz")


@pytest.mark.parametrize(
    ("voltage", "wavelength"), [(300.0, 0.019687), (200.0, 0.025079), (100.0, 0.037014)]
)
def test_ctf_matches_analytic_transfer_function(voltage: float, wavelength: float) -> None:
    """Compare each Fourier coefficient with the CTF built from tabulated wavelengths."""
    shape, voxel = (32, 24, 40), (1.0, 1.5, 0.8)
    delta = np.zeros(shape)
    delta[0, 0, 0] = 1.0
    out = apply_ctf(
        delta, voxel, defoc=0.5, cs=2.7, voltage=voltage, amplitude_contrast=0.1, b_factor=40.0
    )
    freqs = np.meshgrid(
        *(np.fft.fftfreq(n, v) for n, v in zip(shape, voxel, strict=True)), indexing="ij"
    )
    k = np.sqrt(sum(f**2 for f in freqs))
    phase = np.pi * wavelength * 5000.0 * k**2 - 0.5 * np.pi * 2.7e7 * wavelength**3 * k**4
    expected = -np.sin(phase + np.arcsin(0.1)) * np.exp(-40.0 * k**2 / 4)
    np.testing.assert_allclose(np.fft.fftn(out), expected, atol=5e-3)


@pytest.mark.parametrize("use_bfactors", [False, True])
def test_resolution_blur_follows_8_d_squared(tmp_path: Path, use_bfactors: bool) -> None:
    pdb = write_pdb(tmp_path / "a.pdb", [(0.0, 0.0, 0.0)])
    amplitudes = []
    for resolution in (3.0, 6.0):
        grid, _ = generate_density_map(
            pdb, resolution, grid_spacing=0.75, margin=18.0, use_bfactors=use_bfactors
        )
        transform = np.abs(np.fft.fftn(np.array(grid)))
        amplitudes.append(transform[3, 0, 0] / transform[0, 0, 0])
    k = 3 / 36.0
    expected = np.exp(-8.0 * (6.0**2 - 3.0**2) * k**2 / 4)
    assert amplitudes[1] / amplitudes[0] == pytest.approx(expected, rel=0.02)


def test_atomic_bfactors_only_apply_when_requested(tmp_path: Path) -> None:
    atoms = [(0.0, 0.0, 0.0), (18.0, 0.0, 0.0)]
    pdb = write_pdb(tmp_path / "b.pdb", atoms, b_factors=[10.0, 150.0])
    for use_bfactors in (False, True):
        grid, origin = generate_density_map(pdb, 3.0, grid_spacing=0.5, use_bfactors=use_bfactors)
        low_b, high_b = (
            grid.interpolate_value(gemmi.Position(*(np.array(a) - origin))) for a in atoms
        )
        if use_bfactors:
            assert low_b > 1.5 * high_b
        else:
            assert low_b == pytest.approx(high_b, rel=0.02)


def test_anisotropic_bfactors_ignored_by_default(tmp_path: Path) -> None:
    aniso = (0.9, 0.05, 0.05, 0.0, 0.0, 0.0)
    plain = write_pdb(tmp_path / "p.pdb", ATOMS)
    with_aniso = write_pdb(tmp_path / "a.pdb", ATOMS, aniso=aniso)
    assert gemmi.read_structure(with_aniso)[0]["A"][0][0].aniso.nonzero()
    maps = [np.array(generate_density_map(p, 3.0)[0]) for p in (plain, with_aniso)]
    np.testing.assert_allclose(maps[0], maps[1])
    maps_b = [
        np.array(generate_density_map(p, 3.0, use_bfactors=True)[0]) for p in (plain, with_aniso)
    ]
    assert not np.allclose(maps_b[0], maps_b[1])


def test_box_uses_only_first_model(tmp_path: Path) -> None:
    atoms = [(0.0, 0.0, 0.0), (60.0, 0.0, 0.0)]
    multi = write_pdb(tmp_path / "multi.pdb", atoms, separate_models=True)
    single = write_pdb(tmp_path / "single.pdb", atoms[:1])
    np.testing.assert_allclose(
        np.array(generate_density_map(multi, 4.0)[0]),
        np.array(generate_density_map(single, 4.0)[0]),
    )


def test_noise_level_independent_of_padding(tmp_path: Path) -> None:
    pdb = write_pdb(tmp_path / "in.pdb", ATOMS)
    sigmas = []
    for margin in (8.0, 40.0):
        grid, _ = generate_density_map(pdb, 4.0, grid_spacing=1.0, margin=margin)
        data = np.array(grid)
        noisy = add_noise(data, 2.0, molecular_mask(data), rng=np.random.default_rng(1))
        sigmas.append(np.std(noisy - data))
    assert sigmas[1] == pytest.approx(sigmas[0], rel=0.05)


def test_noise_has_requested_snr_and_is_reproducible() -> None:
    data = np.zeros((40, 40, 40))
    data[10:30, 10:30, 10:30] = 3.0
    mask = data > 0
    noisy = add_noise(data, 4.0, mask, rng=np.random.default_rng(7))
    assert np.std(noisy - data) == pytest.approx(1.5, rel=0.02)
    np.testing.assert_array_equal(noisy, add_noise(data, 4.0, mask, rng=np.random.default_rng(7)))


def test_noise_and_mask_reject_bad_input() -> None:
    data = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="SNR"):
        add_noise(data, 0.0, data > 0)
    with pytest.raises(ValueError, match="shapes"):
        add_noise(data, 1.0, np.ones((4, 4, 5), dtype=bool))
    with pytest.raises(ValueError, match="empty"):
        add_noise(data, 1.0, data > 2)
    with pytest.raises(ValueError, match="positive density"):
        molecular_mask(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="fraction"):
        molecular_mask(data, density_fraction=0.0)


@pytest.mark.parametrize(
    ("second_spacing", "message"), [(3.0, "different voxel sizes"), (0.0, "positive voxel size")]
)
def test_validate_rejects_bad_voxel_sizes(
    tmp_path: Path, second_spacing: float, message: str
) -> None:
    data = np.random.default_rng(0).random((12, 12, 12))
    paths = [str(tmp_path / "1.mrc"), str(tmp_path / "2.mrc")]
    for path, spacing in zip(paths, (1.0, second_spacing), strict=True):
        save_mrc(data, path, spacing=(spacing,) * 3)
    result = CliRunner().invoke(validate_cli, paths)
    assert result.exit_code != 0
    assert message in result.output


def test_ccc_known_value() -> None:
    a = np.array([[[1.0, 2.0, 3.0]]])
    assert compute_ccc(a, np.array([[[1.0, 3.0, 2.0]]])) == pytest.approx(0.5)


def test_large_maps_are_not_overwritten() -> None:
    """NumPy before 2.3.2 on Python 3.14 reuses named arrays over 256 KiB as scratch space."""
    rng = np.random.default_rng(0)
    a, b = rng.random((48, 48, 48)), rng.random((48, 48, 48))
    a_before, b_before = a.copy(), b.copy()
    assert abs(compute_ccc(a, b)) < 0.05
    apply_ctf(a, (1.0, 1.0, 1.0))
    np.testing.assert_array_equal(a, a_before)
    np.testing.assert_array_equal(b, b_before)
