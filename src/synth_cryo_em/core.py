from typing import Any, Literal

import gemmi
import mrcfile
import numpy as np
import numpy.typing as npt


def generate_density_map(
    input_path: str,
    resolution: float,
    grid_spacing: float | None = None,
    use_bfactors: bool = False,
    margin: float | None = None,
) -> tuple[gemmi.FloatGrid, npt.NDArray[np.float64]]:
    """
    Generate a density map from an atomic model file (PDB, mmCIF, BCIF) using gemmi.

    Args:
        input_path (str): Path to the input structure file.
        resolution (float): Target resolution in Angstroms.
        grid_spacing (float, optional): Grid spacing (pixel size) in Angstroms. Defaults to resolution / 3.0.
        use_bfactors (bool, optional): If True, add the atomic B-factors (including anisotropic
            ones) to the global resolution blur, giving local resolution. If False, only the
            resolution blur is applied. Defaults to False.
        margin (float, optional): Margin around the structure in Angstroms. Defaults to resolution * 2.0.

    Only the first model of a multi-model file is used.

    Returns:
        tuple: A tuple containing:
            - gemmi.FloatGrid: The 3D density grid. ``np.array(grid)`` is indexed (x, y, z).
            - numpy.ndarray: The (x, y, z) origin coordinate of the map.
    """
    if resolution <= 0:
        raise ValueError(f"Resolution must be positive, got {resolution}")
    if grid_spacing is not None and grid_spacing <= 0:
        raise ValueError(f"Grid spacing must be positive, got {grid_spacing}")
    if margin is not None and margin < 0:
        raise ValueError(f"Margin must be non-negative, got {margin}")

    st = gemmi.read_structure(input_path)
    # If grid_spacing is not provided, use a rule of thumb (resolution / 3 or 4)
    if grid_spacing is None:
        grid_spacing = resolution / 3.0

    # Only the first model is drawn, so only it may determine the box
    while len(st) > 1:
        del st[-1]

    # Get all atomic positions
    positions_list: list[list[float]] = []
    for model in st:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    positions_list.append(atom.pos.tolist())

    if not positions_list:
        raise ValueError("No atoms found in structure")

    positions = np.array(positions_list)
    if margin is None:
        margin = resolution * 2.0

    min_pos = positions.min(axis=0) - margin
    max_pos = positions.max(axis=0) + margin
    size = max_pos - min_pos

    st_shifted = st.clone()
    # Ensure spacegroup is P1 for the synthetic box to avoid incorrect symmetry applications
    st_shifted.spacegroup_hm = "P1"
    cell = gemmi.UnitCell(size[0], size[1], size[2], 90, 90, 90)
    st_shifted.cell = cell

    for model in st_shifted:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    atom.pos.x -= min_pos[0]
                    atom.pos.y -= min_pos[1]
                    atom.pos.z -= min_pos[2]

    # Map the atoms to the grid using DensityCalculatorE
    calc = gemmi.DensityCalculatorE()
    calc.d_min = resolution

    # Calculate sampling rate to match grid_spacing
    # spacing = d_min / (2 * rate)  => rate = d_min / (2 * spacing)
    calc.rate = resolution / (2.0 * grid_spacing)

    # Initialize grid
    calc.set_grid_cell_and_spacegroup(st_shifted)

    # Global blur representing the target resolution (common heuristic: B = 8 * d^2).
    # Gemmi adds this to each atom's own B-factor. d_min alone only affects grid sampling.
    calc.blur = 8.0 * resolution**2

    if not use_bfactors:
        # Discard isotropic and anisotropic atomic B-factors, leaving only the global blur.
        for model in st_shifted:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        atom.b_iso = 0.0
                        atom.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)

    calc.initialize_grid()
    if len(st_shifted) > 0:
        calc.put_model_density_on_grid(st_shifted[0])

    return calc.grid, min_pos


def apply_ctf(
    data: npt.NDArray[np.float64],
    voxel_size: tuple[float, float, float],
    defoc: float = 2.0,
    cs: float = 2.7,
    voltage: float = 300,
    amplitude_contrast: float = 0.1,
    b_factor: float = 0.0,
) -> npt.NDArray[np.float64]:
    """
    Apply a simple Contrast Transfer Function (CTF) to the 3D data.

    A microscope applies the CTF to 2D projections. Applying it to a 3D map, as done
    here, is an approximation.

    Args:
        data (numpy.ndarray): The input 3D density map.
        voxel_size (tuple): Voxel size in Angstroms along each array axis, in array order.
        defoc (float, optional): Defocus in micrometers. Defaults to 2.0.
        cs (float, optional): Spherical aberration in mm. Defaults to 2.7.
        voltage (float, optional): Acceleration voltage in kV. Defaults to 300.
        amplitude_contrast (float, optional): Amplitude contrast fraction. Defaults to 0.1.
        b_factor (float, optional): Envelope function B-factor. Defaults to 0.0.

    Returns:
        numpy.ndarray: The CTF-corrupted 3D density map.
    """
    if any(v <= 0 for v in voxel_size):
        raise ValueError(f"Voxel size dimensions must be positive, got {voxel_size}")
    if voltage <= 0:
        raise ValueError(f"Voltage must be positive, got {voltage}")
    if not (0 <= abs(amplitude_contrast) <= 1):
        raise ValueError(f"Amplitude contrast must be between -1 and 1, got {amplitude_contrast}")

    # Constants
    wl = 12.2643 / np.sqrt(voltage * 1000 + 0.97845 * voltage**2)  # wavelength in Angstroms
    cs_a = cs * 1e7  # cs in Angstroms
    defoc_a = defoc * 10000  # defocus in Angstroms

    # Array axes may be in any order as long as voxel_size matches them
    nz, ny, nx = data.shape
    kz = np.fft.fftfreq(nz, d=voxel_size[0])
    ky = np.fft.fftfreq(ny, d=voxel_size[1])
    kx = np.fft.fftfreq(nx, d=voxel_size[2])

    Kz, Ky, Kx = np.meshgrid(kz, ky, kx, indexing="ij")
    k2 = Kz**2 + Ky**2 + Kx**2

    # Phase shift
    chi = np.pi * wl * k2 * (defoc_a - 0.5 * wl**2 * k2 * cs_a)

    # CTF
    ctf = -(np.sqrt(1 - amplitude_contrast**2) * np.sin(chi) + amplitude_contrast * np.cos(chi))

    # Envelope function
    if b_factor > 0:
        envelope = np.exp(-b_factor * k2 / 4.0)
        ctf *= envelope

    # Apply in Fourier domain
    data_f = np.fft.fftn(data)
    data_f *= ctf
    return np.real(np.fft.ifftn(data_f))


def molecular_mask(
    density: npt.NDArray[Any], density_fraction: float = 0.95
) -> npt.NDArray[np.bool_]:
    """
    Mask the molecule as the densest voxels holding a given fraction of the total density.

    Unlike a whole-box average, the result does not depend on the amount of empty padding.

    Args:
        density (numpy.ndarray): Clean density map, before CTF and noise.
        density_fraction (float, optional): Fraction of positive density to enclose. Defaults to 0.95.

    Returns:
        numpy.ndarray: Boolean mask with the same shape as the input.
    """
    if not 0 < density_fraction <= 1:
        raise ValueError(f"Density fraction must be in (0, 1], got {density_fraction}")
    positive = np.clip(density.astype(np.float64), 0.0, None)
    descending = np.sort(positive, axis=None)[::-1]
    cumulative = np.cumsum(descending)
    if cumulative[-1] == 0:
        raise ValueError("Cannot mask a map without positive density")
    cutoff = descending[np.searchsorted(cumulative, density_fraction * cumulative[-1])]
    return np.asarray((positive >= cutoff) & (positive > 0), dtype=np.bool_)


def add_noise(
    data: npt.NDArray[Any],
    snr: float,
    mask: npt.NDArray[np.bool_],
    rng: np.random.Generator | None = None,
) -> npt.NDArray[np.float64]:
    """
    Add white Gaussian noise at an SNR defined inside a molecular mask.

    SNR is the mean squared signal within the mask divided by the noise variance. Noise is
    added to the whole box.

    Args:
        data (numpy.ndarray): The input 3D map.
        snr (float): Signal-to-noise ratio. Must be positive.
        mask (numpy.ndarray): Boolean mask of the molecule, e.g. from `molecular_mask`.
        rng (numpy.random.Generator, optional): Random generator, for reproducible noise.

    Returns:
        numpy.ndarray: The noisy map.
    """
    if not snr > 0:
        raise ValueError(f"SNR must be positive, got {snr}")
    if mask.shape != data.shape:
        raise ValueError(f"Mask and map have different shapes: {mask.shape} vs {data.shape}")
    if not mask.any():
        raise ValueError("Mask is empty")
    if rng is None:
        rng = np.random.default_rng()
    signal = data.astype(np.float64)
    sigma = float(np.sqrt(np.mean(signal[mask] ** 2) / snr))
    return np.asarray(signal + rng.normal(0.0, sigma, signal.shape), dtype=np.float64)


def compute_ccc(data1: npt.NDArray[Any], data2: npt.NDArray[Any]) -> float:
    """
    Compute the Cross-Correlation Coefficient (CCC) between two 3D maps.

    Args:
        data1 (numpy.ndarray): The first 3D density map.
        data2 (numpy.ndarray): The second 3D density map.

    Returns:
        float: The Pearson cross-correlation coefficient between the two maps.
    """
    if data1.shape != data2.shape:
        raise ValueError(f"Maps have different shapes: {data1.shape} vs {data2.shape}")

    # Flatten and convert to float64 for precision
    d1 = data1.astype(np.float64).ravel()
    d2 = data2.astype(np.float64).ravel()

    d1 = d1 - np.mean(d1)
    d2 = d2 - np.mean(d2)

    num = np.sum(d1 * d2)
    den = np.sqrt(np.sum(d1**2) * np.sum(d2**2))

    if den == 0:
        return 0.0
    return float(np.clip(num / den, -1.0, 1.0))


def save_mrc(
    data: npt.NDArray[Any],
    output_path: str,
    origin: npt.ArrayLike = (0, 0, 0),
    spacing: npt.ArrayLike = (1, 1, 1),
    axis_order: Literal["xyz", "zyx"] = "xyz",
) -> None:
    """
    Save numpy array to an MRC file.

    MRC files store arrays as (z, y, x). Gemmi grids are (x, y, z), so by default the array
    is transposed on writing.

    Args:
        data (numpy.ndarray): The 3D density map to save.
        output_path (str): Path to the output MRC file.
        origin (tuple, optional): The origin coordinates (x, y, z). Defaults to (0, 0, 0).
        spacing (tuple, optional): The voxel size in Angstroms (x, y, z). Defaults to (1, 1, 1).
        axis_order (str, optional): Index order of `data`. Use "xyz" for maps from
            `generate_density_map` and "zyx" for arrays read with mrcfile. `origin` and
            `spacing` are always (x, y, z). Defaults to "xyz".
    """
    if axis_order not in ("xyz", "zyx"):
        raise ValueError(f"axis_order must be 'xyz' or 'zyx', got {axis_order!r}")
    if axis_order == "xyz":
        data = data.transpose(2, 1, 0)

    # Convert origin and spacing to 1D arrays for easier indexing if they aren't already
    origin_arr = np.asarray(origin)
    spacing_arr = np.asarray(spacing)

    with mrcfile.new(output_path, overwrite=True) as mrc:
        mrc.set_data(data.astype(np.float32))
        mrc.voxel_size = (float(spacing_arr[0]), float(spacing_arr[1]), float(spacing_arr[2]))
        # mrcfile uses x, y, z for origin
        mrc.header.origin.x = float(origin_arr[0])
        mrc.header.origin.y = float(origin_arr[1])
        mrc.header.origin.z = float(origin_arr[2])
        mrc.update_header_from_data()
