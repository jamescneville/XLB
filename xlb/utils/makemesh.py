"""Multi-resolution voxel mesher (improved).

Changes relative to the original makemesh.py are tagged [IMPROVED-n]:

  1. Origin fix.  Open3D's default voxel grid is centred on the mesh minimum, i.e. its lattice is offset
     by up to +/-0.5 cell from the snapped origin the mesher assigns to the returned indices.  The grid
     is now pinned to the snapped origin (create_from_triangle_mesh_within_bounds) and the result is
     verified, so index i really is the cell [origin + i*dx, origin + (i+1)*dx).
  2. Grow stage.  The (always box-shaped) growth kernel is applied as three separable 1-D passes with early
     exit instead of a brute-force kx*ky*kz window per voxel.  The old uint8 accumulator could wrap to 0
     when the number of set voxels in the window was a multiple of 256; the new passes cannot.
  3. Remove stage.  Voxels are cleared by a launch over the mask itself; the host-side np.argwhere (24 B per
     active voxel) is gone.
  4. Guards.  Silent clipping/rounding/dead checks became explicit errors or warnings.
  5. Housekeeping.  neon import is optional (it is not used here), the device falls back to CPU, and the
     docstring describes what is actually returned.

  6. GPU voxelizer + binary STL reader (see the section marker below).
  7. Host-side overhead (second pass).  np.sum on boolean arrays, bool<->uint8 astype copies around every
     GPU stage, np.pad when nothing needs padding and one full copy of L0 were ~40% of the remaining time
     once the grow stage was fixed.  All replaced by zero-copy views / counts.
  8. More guards (second pass).  Non-finite STL vertices, negative or non-integer padding entries, a padding
     table with too few rows, levels < 1, voxel size <= 0 and a geometry that falls outside the domain now
     raise a clear ValueError instead of a downstream IndexError / TypeError / empty-array crash.

``legacy_origin=True`` reproduces the original voxelization (for A/B regression comparisons only).
"""
import os
import numpy as np
import open3d as o3d
import time
from pathlib import Path
from tabulate import tabulate

try:  # not used in this module; kept as a side-effect import so import order matches the solver
    import neon  # noqa: F401
except ImportError:  # [IMPROVED-5] allows meshing/testing without the neon build
    neon = None
import warp as wp


def _pick_device():
    forced = os.environ.get("XLB_MESH_DEVICE")
    if forced:
        return forced
    try:
        return "cuda" if wp.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cuda"


DEVICE = _pick_device()  # [IMPROVED-5]


# [IMPROVED-7] Zero-copy bool <-> uint8 bridges.  Every kernel in this module reads and writes only 0 or 1, so a
# uint8 result can be reinterpreted as bool without the full-array astype copy the original paid at every stage
# (about 1 s of 4.6 s on DrivAer 5 mm).  `.numpy()` on a CUDA array is already a private host copy.
def _u8(a):
    """Host bool/uint8 array -> C-contiguous uint8 (no copy for contiguous bool input)."""
    a = np.ascontiguousarray(a)
    return a.view(np.uint8) if a.dtype == np.bool_ else a.astype(np.uint8, copy=False)


def _bool(a):
    """uint8 0/1 array coming back from the device -> bool view (no copy)."""
    return a.view(np.bool_)


def generate_mesh(
    levels,
    stl_name,
    voxSize,
    padding_table=None,
    domainMultiplier=None,
    close=True,
    ground_refinement_level=-1,
    ground_voxel_height=4,
    downsample=-1,
    legacy_origin=False,
):
    """
    Generate a multi-resolution voxel grid based on an STL file.

    This function serves as a high-level interface to create a multi-resolution voxel grid by
    voxelizing an STL file and processing it across multiple resolution levels.

    Parameters
    ----------
    levels : int
        The number of resolution levels in the multi-resolution grid. Must be a positive integer.
    stl_name : str
        The file path or name of the STL file to be voxelized (e.g., "sphere.stl").
        The geometry must already sit in the positive octant of the domain (domain minimum is the origin).
    voxSize : float
        The voxel size at the finest resolution level, in meters. Must be positive.
    padding_table : list of lists
        A list where each inner list contains six integers [xn, xp, yn, yp, zn, zp]
        representing padding in negative and positive x, y, z directions for each level.
    domainMultiplier : dictionary
        Scale of the domain beyond the geometry in a given direction ('x', 'y', 'z' are used here; the
        negative-side entries are applied by the caller when it positions the STL).
    close : bool, optional
        If True, applies a closing operation to fill gaps or islands in the voxel grid at each level.
        Default is True.
    ground_refinement_level : int, optional
        The level at which to apply ground refinement (e.g., adding a solid ground layer).
        If -1, no ground refinement is performed. Default is -1.
    ground_voxel_height : int, optional
        The number of voxels to use during ground_refinement.
    downsample : int, optional
        The highest level (inclusive) to downsample when saving data, doubling voxel sizes for levels
        0 to `downsample`. If -1, no downsampling is applied. Default is -1.
    legacy_origin : bool, optional
        Reproduce the original (phase-dependent) Open3D voxel placement. For regression comparison only.

    Returns
    -------
    level_data : list of tuples
        A list where each tuple corresponds to a resolution level and contains:
        - dr : numpy.ndarray
            The voxel matrix (3D boolean array) for the level (True = cell is active on this level).
        - ratio : int
            The level's voxel size in units of the finest voxel size (1, 2, 4, ...).
        - origin : numpy.ndarray (int)
            The level's grid origin in units of the level's own voxel size (non-negative integer index
            of the level's first cell on the global lattice).
        - l : int
            The level number (0 to `levels - 1`).
    """
    if not padding_table:
        padding_table = [
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2, 2],
        ]
    if not domainMultiplier:
        domainMultiplier = {
            "-x": 0,
            "x": 0,
            "-y": 0,
            "y": 0,
            "z": 0,
            "-z": 0,
        }
    kernel = calculate_kernel(padding_table)
    return makeMesh(
        levels,
        stl_name,
        voxSize,
        kernel,
        domainMultiplier,
        close=close,
        ground_refinement_level=ground_refinement_level,
        ground_voxel_height=ground_voxel_height,
        downsample=downsample,
        legacy_origin=legacy_origin,
    )


# Warp kernels for voxel operations: grow, fill, remove, and crop


# Copy input matrix into a padded matrix on GPU
@wp.kernel
def copy_to_padded_kernel(input: wp.array3d(dtype=wp.uint8), padded: wp.array3d(dtype=wp.uint8), pad_x: int, pad_y: int, pad_z: int):
    i, j, k = wp.tid()
    if i < input.shape[0] and j < input.shape[1] and k < input.shape[2]:
        padded[i + pad_x, j + pad_y, k + pad_z] = input[i, j, k]


# General (non-box) growth kernel: OR over the kernel window.  [IMPROVED-2] int32 flag + early exit
# (the original accumulated a uint8 sum, which wraps to 0 when the window count is a multiple of 256).
@wp.kernel
def convolution_kernel(
    padded: wp.array3d(dtype=wp.uint8), kernel: wp.array3d(dtype=wp.uint8), output: wp.array3d(dtype=wp.uint8), kx: int, ky: int, kz: int
):
    i, j, k = wp.tid()
    if i >= padded.shape[0] or j >= padded.shape[1] or k >= padded.shape[2]:
        return
    hit = int(0)
    for di in range(kx):
        for dj in range(ky):
            for dk in range(kz):
                if hit == 0 and kernel[di, dj, dk] != wp.uint8(0):
                    ii = i + di - kx // 2
                    jj = j + dj - ky // 2
                    kk = k + dk - kz // 2
                    if 0 <= ii < padded.shape[0] and 0 <= jj < padded.shape[1] and 0 <= kk < padded.shape[2]:
                        if padded[ii, jj, kk] != wp.uint8(0):
                            hit = 1
    if hit > 0:
        output[i, j, k] = wp.uint8(1)
    else:
        output[i, j, k] = wp.uint8(0)


# [IMPROVED-2] Separable box dilation: dst[p] = OR_{o in [lo, hi]} src[p + o] along one axis (zero outside).
@wp.kernel
def dilate_x_kernel(src: wp.array3d(dtype=wp.uint8), dst: wp.array3d(dtype=wp.uint8), lo: int, hi: int):
    i, j, k = wp.tid()
    a = wp.max(i + lo, 0)
    b = wp.min(i + hi, src.shape[0] - 1)
    res = wp.uint8(0)
    for q in range(a, b + 1):
        if src[q, j, k] != wp.uint8(0):
            res = wp.uint8(1)
            break
    dst[i, j, k] = res


@wp.kernel
def dilate_y_kernel(src: wp.array3d(dtype=wp.uint8), dst: wp.array3d(dtype=wp.uint8), lo: int, hi: int):
    i, j, k = wp.tid()
    a = wp.max(j + lo, 0)
    b = wp.min(j + hi, src.shape[1] - 1)
    res = wp.uint8(0)
    for q in range(a, b + 1):
        if src[i, q, k] != wp.uint8(0):
            res = wp.uint8(1)
            break
    dst[i, j, k] = res


@wp.kernel
def dilate_z_kernel(src: wp.array3d(dtype=wp.uint8), dst: wp.array3d(dtype=wp.uint8), lo: int, hi: int):
    i, j, k = wp.tid()
    a = wp.max(k + lo, 0)
    b = wp.min(k + hi, src.shape[2] - 1)
    res = wp.uint8(0)
    for q in range(a, b + 1):
        if src[i, j, q] != wp.uint8(0):
            res = wp.uint8(1)
            break
    dst[i, j, k] = res


def _box_offsets(kernel):
    """If `kernel` is a solid axis-aligned box of ones, return (lo, hi) per axis in the convention of
    convolution_kernel (out[i] = OR_{o in [lo, hi]} in[i + o]); otherwise None."""
    k = np.asarray(kernel).astype(bool)
    idx = np.argwhere(k)
    if idx.size == 0:
        return None
    mn, mx = idx.min(axis=0), idx.max(axis=0)
    if not k[mn[0]:mx[0] + 1, mn[1]:mx[1] + 1, mn[2]:mx[2] + 1].all():
        return None
    half = np.array(k.shape) // 2
    return [int(x) for x in (mn - half)], [int(x) for x in (mx - half)]


# Expand a voxel matrix using convolution-based growth on GPU
def grow_gpu(matrix, voxSize, origin, kernel):
    pad = (np.array(kernel.shape) * 0.5).astype(int)
    print("    Grow padding: ", pad)
    box = _box_offsets(kernel)
    wp_matrix = wp.array(_u8(matrix), dtype=wp.uint8, device=DEVICE)
    padded_shape = tuple(int(s) for s in (np.array(matrix.shape) + 2 * pad))
    padded = wp.zeros(padded_shape, dtype=wp.uint8, device=DEVICE)
    nx, ny, nz = (int(s) for s in matrix.shape)
    wp.launch(kernel=copy_to_padded_kernel, dim=(nx, ny, nz), inputs=[wp_matrix, padded, int(pad[0]), int(pad[1]), int(pad[2])], device=DEVICE)
    if box is not None:
        lo, hi = box
        tmp = wp.zeros(padded_shape, dtype=wp.uint8, device=DEVICE)
        out = wp.zeros(padded_shape, dtype=wp.uint8, device=DEVICE)
        wp.launch(kernel=dilate_x_kernel, dim=padded_shape, inputs=[padded, tmp, lo[0], hi[0]], device=DEVICE)
        wp.launch(kernel=dilate_y_kernel, dim=padded_shape, inputs=[tmp, out, lo[1], hi[1]], device=DEVICE)
        wp.launch(kernel=dilate_z_kernel, dim=padded_shape, inputs=[out, tmp, lo[2], hi[2]], device=DEVICE)
        result = tmp
    else:
        wp_kernel = wp.array(kernel.astype(np.uint8), dtype=wp.uint8, device=DEVICE)
        result = wp.zeros(padded_shape, dtype=wp.uint8, device=DEVICE)
        kx, ky, kz = (int(s) for s in kernel.shape)
        wp.launch(kernel=convolution_kernel, dim=padded_shape, inputs=[padded, wp_kernel, result, kx, ky, kz], device=DEVICE)
    wp.synchronize()
    r = _bool(result.numpy())
    kernel_shape = np.array(kernel.shape)
    originPad = origin - (kernel_shape - 1) * voxSize * 0.5
    return r, originPad


# Compute OR of 2x2x2 blocks in a padded matrix on GPU
@wp.kernel
def compute_or_blocks(padded: wp.array3d(dtype=wp.uint8), or_results: wp.array3d(dtype=wp.uint8)):
    bx, by, bz = wp.tid()
    if bx >= or_results.shape[0] or by >= or_results.shape[1] or bz >= or_results.shape[2]:
        return
    result = wp.uint8(0)
    for di in range(2):
        for dj in range(2):
            for dk in range(2):
                if padded[bx * 2 + di, by * 2 + dj, bz * 2 + dk] != 0:
                    result = wp.uint8(1)
                    break
            if result != 0:
                break
        if result != 0:
            break
    or_results[bx, by, bz] = result


# Perform binary dilation with a cross-shaped element on GPU
@wp.kernel
def binary_dilation_cross(input: wp.array3d(dtype=wp.uint8), output: wp.array3d(dtype=wp.uint8)):
    i, j, k = wp.tid()
    if i >= input.shape[0] or j >= input.shape[1] or k >= input.shape[2]:
        return
    result = wp.uint8(0)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                if (dx == 0 and dy == 0 and dz == 0) or (abs(dx) + abs(dy) + abs(dz) == 1):
                    ii = wp.clamp(i + dx, 0, input.shape[0] - 1)
                    jj = wp.clamp(j + dy, 0, input.shape[1] - 1)
                    kk = wp.clamp(k + dz, 0, input.shape[2] - 1)
                    if input[ii, jj, kk] != 0:
                        result = wp.uint8(1)
                        break
            if result != 0:
                break
        if result != 0:
            break
    output[i, j, k] = result


# Perform binary erosion with a cross-shaped element on GPU
@wp.kernel
def binary_erosion_cross(input: wp.array3d(dtype=wp.uint8), output: wp.array3d(dtype=wp.uint8)):
    i, j, k = wp.tid()
    if i >= input.shape[0] or j >= input.shape[1] or k >= input.shape[2]:
        return
    result = wp.uint8(1)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                if (dx == 0 and dy == 0 and dz == 0) or (abs(dx) + abs(dy) + abs(dz) == 1):
                    ii = wp.clamp(i + dx, 0, input.shape[0] - 1)
                    jj = wp.clamp(j + dy, 0, input.shape[1] - 1)
                    kk = wp.clamp(k + dz, 0, input.shape[2] - 1)
                    if input[ii, jj, kk] == 0:
                        result = wp.uint8(0)
                        break
            if result == 0:
                break
        if result == 0:
            break
    output[i, j, k] = result


# Expand OR results back to the padded matrix size on GPU
@wp.kernel
def expand_or_results(or_results: wp.array3d(dtype=wp.uint8), padded: wp.array3d(dtype=wp.uint8)):
    i, j, k = wp.tid()
    if i >= padded.shape[0] or j >= padded.shape[1] or k >= padded.shape[2]:
        return
    bx = i // 2
    by = j // 2
    bz = k // 2
    padded[i, j, k] = or_results[bx, by, bz]


# Extract the central region of a padded matrix on GPU
@wp.kernel
def extract_center(input: wp.array3d(dtype=wp.uint8), output: wp.array3d(dtype=wp.uint8), px: int, py: int, pz: int):
    i, j, k = wp.tid()
    if i < output.shape[0] and j < output.shape[1] and k < output.shape[2]:
        output[i, j, k] = input[i + px, j + py, k + pz]


# Pad an array with zeros on GPU
def pad_array_zeros_gpu(input_arr, pad_width):
    px, py, pz = pad_width
    shape = input_arr.shape
    padded_shape = (shape[0] + 2 * px, shape[1] + 2 * py, shape[2] + 2 * pz)
    padded = wp.zeros(padded_shape, dtype=wp.uint8, device=DEVICE)
    nx, ny, nz = shape
    wp.launch(kernel=copy_to_padded_kernel, dim=(nx, ny, nz), inputs=[input_arr, padded, px, py, pz], device=DEVICE)
    return padded


# Fill a voxel matrix with optional closing operation on GPU
def fill_gpu(matrix, voxSize, origin, close):
    a = (origin / voxSize) % 2
    inds = np.isclose(a, np.round(a), atol=1e-8)
    a[inds] = np.round(a[inds])
    paddingLo = np.floor(a).astype(int)
    paddingHi = np.round((matrix.shape + paddingLo) % 2).astype(int)
    originPad = origin - paddingLo * voxSize
    wp_matrix = wp.array(_u8(matrix), dtype=wp.uint8, device=DEVICE)
    padded_shape = tuple(np.array(matrix.shape) + paddingLo + paddingHi)
    padded = wp.zeros(padded_shape, dtype=wp.uint8, device=DEVICE)
    nx, ny, nz = matrix.shape
    wp.launch(kernel=copy_to_padded_kernel, dim=(nx, ny, nz), inputs=[wp_matrix, padded, paddingLo[0], paddingLo[1], paddingLo[2]], device=DEVICE)
    or_results_shape = tuple(np.array(padded_shape) // 2)
    or_results = wp.zeros(or_results_shape, dtype=wp.uint8, device=DEVICE)
    nx, ny, nz = or_results_shape
    wp.launch(kernel=compute_or_blocks, dim=(nx, ny, nz), inputs=[padded, or_results], device=DEVICE)
    if close:
        padded_or_results = pad_array_zeros_gpu(or_results, (2, 2, 2))
        nx, ny, nz = padded_or_results.shape
        dilated = wp.zeros(padded_or_results.shape, dtype=wp.uint8, device=DEVICE)
        wp.launch(kernel=binary_dilation_cross, dim=(nx, ny, nz), inputs=[padded_or_results, dilated], device=DEVICE)
        eroded = wp.zeros(padded_or_results.shape, dtype=wp.uint8, device=DEVICE)
        wp.launch(kernel=binary_erosion_cross, dim=(nx, ny, nz), inputs=[dilated, eroded], device=DEVICE)
        nx, ny, nz = or_results_shape
        new_or_results = wp.zeros(or_results_shape, dtype=wp.uint8, device=DEVICE)
        wp.launch(kernel=extract_center, dim=(nx, ny, nz), inputs=[eroded, new_or_results, 2, 2, 2], device=DEVICE)
        or_results = new_or_results
    nx, ny, nz = padded_shape
    wp.launch(kernel=expand_or_results, dim=(nx, ny, nz), inputs=[or_results, padded], device=DEVICE)
    wp.synchronize()
    m = _bool(padded.numpy())
    return m, originPad


# [IMPROVED-3] Clear every voxel of `matrix` that is set in `mask` (mask index + offset), launched over the mask
# itself.  Replaces the host np.argwhere(...) index list (24 B per active voxel, int64 -> int32 copy).
@wp.kernel
def remove_mask_kernel(matrix: wp.array3d(dtype=wp.uint8), mask: wp.array3d(dtype=wp.uint8), ox: int, oy: int, oz: int):
    i, j, k = wp.tid()
    if mask[i, j, k] != wp.uint8(0):
        ix = i + ox
        iy = j + oy
        iz = k + oz
        if 0 <= ix < matrix.shape[0] and 0 <= iy < matrix.shape[1] and 0 <= iz < matrix.shape[2]:
            matrix[ix, iy, iz] = wp.uint8(0)


# Remove specified voxels from a matrix on GPU
def remove_gpu(matrix, origin, removeMat, removeOrigin, voxSize):
    offset = np.round((removeOrigin - origin) / voxSize).astype(int)
    mask_u8 = _u8(removeMat)  # [IMPROVED-7] contiguous first: .any() on the strided df[::2, ::2, ::2] view was slow
    if not mask_u8.any():
        return np.copy(matrix)
    wp_matrix = wp.array(_u8(matrix), dtype=wp.uint8, device=DEVICE)
    wp_mask = wp.array(mask_u8, dtype=wp.uint8, device=DEVICE)
    wp.launch(
        kernel=remove_mask_kernel,
        dim=tuple(int(s) for s in removeMat.shape),
        inputs=[wp_matrix, wp_mask, int(offset[0]), int(offset[1]), int(offset[2])],
        device=DEVICE,
    )
    wp.synchronize()
    return _bool(wp_matrix.numpy())


# Copy a cropped region from a matrix on GPU
@wp.kernel
def copy_cropped(mat: wp.array3d(dtype=wp.uint8), cropped: wp.array3d(dtype=wp.uint8), offset_x: int, offset_y: int, offset_z: int):
    i, j, k = wp.tid()
    if i < cropped.shape[0] and j < cropped.shape[1] and k < cropped.shape[2]:
        cropped[i, j, k] = mat[i + offset_x, j + offset_y, k + offset_z]


# Crop a voxel matrix to a specified domain on GPU
def crop_gpu(mat, origin, domainMin, domainMax, v):
    cMin = np.round((domainMin - origin) / v).astype(int)
    cMax = np.round((domainMax - origin) / v).astype(int)
    cropMin = np.maximum(cMin, 0)
    cropMax = np.minimum(cMax, mat.shape)
    cropped_shape = tuple(cropMax - cropMin)
    if any(s <= 0 for s in cropped_shape):
        # [IMPROVED-8] the original returned an empty array here, which crashed later with an obscure warp/numpy error
        raise ValueError(
            f"The voxelized geometry does not overlap the domain [{domainMin}, {domainMax}] "
            f"(grid origin {origin}, shape {mat.shape}, voxel {v}); check the STL position and the domain multipliers."
        )
    wp_mat = wp.array(_u8(mat), dtype=wp.uint8, device=DEVICE)
    wp_cropped = wp.zeros(cropped_shape, dtype=wp.uint8, device=DEVICE)
    nx, ny, nz = cropped_shape
    wp.launch(kernel=copy_cropped, dim=(nx, ny, nz), inputs=[wp_mat, wp_cropped, cropMin[0], cropMin[1], cropMin[2]], device=DEVICE)
    wp.synchronize()
    cropMat = _bool(wp_cropped.numpy())
    origin = origin + cropMin * v
    return cropMat, origin


def pad_to_even(grid):
    shape = grid.shape
    # Calculate padding: 0 if even, 1 if odd, added to the upper side
    pad_width = [(0, 1 if s % 2 != 0 else 0) for s in shape]
    if not any(pw[1] for pw in pad_width):
        return grid  # [IMPROVED-7] already even: np.pad would copy the whole array for nothing
    padded_grid = np.pad(grid, pad_width, mode="constant", constant_values=False)
    # Check if any padding was added
    padding_added = [pw[1] for pw in pad_width]  # Extract upper padding for each dimension
    if any(p > 0 for p in padding_added):
        # Map axis indices to x, y, z and report only dimensions with padding
        padding_str = ", ".join([f"{'xyz'[i]} by {p}" for i, p in enumerate(padding_added) if p > 0])
        print(f"    Padded {padding_str}")
    return padded_grid


# [IMPROVED-6] GPU conservative triangle voxelizer.  Same separating-axis triangle/box test as Open3D's
# IntersectionTest::TriangleAABB (Akenine-Moeller), in float64, on the lattice cell [i*dx, (i+1)*dx]^3.
# Replaces Open3D's single-threaded CPU voxelization plus the Python loop over Voxel objects.
@wp.func
def _sep(pa: wp.float64, pb: wp.float64, rad: wp.float64) -> bool:
    mn = wp.min(pa, pb)
    mx = wp.max(pa, pb)
    return mn > rad or mx < -rad


@wp.func
def _tri_box_overlap(
    cx: wp.float64, cy: wp.float64, cz: wp.float64, h: wp.float64, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d
) -> bool:
    v0x = a[0] - cx
    v0y = a[1] - cy
    v0z = a[2] - cz
    v1x = b[0] - cx
    v1y = b[1] - cy
    v1z = b[2] - cz
    v2x = c[0] - cx
    v2y = c[1] - cy
    v2z = c[2] - cz
    e0x = v1x - v0x
    e0y = v1y - v0y
    e0z = v1z - v0z
    e1x = v2x - v1x
    e1y = v2y - v1y
    e1z = v2z - v1z
    e2x = v0x - v2x
    e2y = v0y - v2y
    e2z = v0z - v2z

    # --- edge e0 ---
    fex = wp.abs(e0x)
    fey = wp.abs(e0y)
    fez = wp.abs(e0z)
    if _sep(e0z * v0y - e0y * v0z, e0z * v2y - e0y * v2z, fez * h + fey * h):
        return False
    if _sep(-e0z * v0x + e0x * v0z, -e0z * v2x + e0x * v2z, fez * h + fex * h):
        return False
    if _sep(e0y * v1x - e0x * v1y, e0y * v2x - e0x * v2y, fey * h + fex * h):
        return False
    # --- edge e1 ---
    fex = wp.abs(e1x)
    fey = wp.abs(e1y)
    fez = wp.abs(e1z)
    if _sep(e1z * v0y - e1y * v0z, e1z * v2y - e1y * v2z, fez * h + fey * h):
        return False
    if _sep(-e1z * v0x + e1x * v0z, -e1z * v2x + e1x * v2z, fez * h + fex * h):
        return False
    if _sep(e1y * v0x - e1x * v0y, e1y * v1x - e1x * v1y, fey * h + fex * h):
        return False
    # --- edge e2 ---
    fex = wp.abs(e2x)
    fey = wp.abs(e2y)
    fez = wp.abs(e2z)
    if _sep(e2z * v0y - e2y * v0z, e2z * v1y - e2y * v1z, fez * h + fey * h):
        return False
    if _sep(-e2z * v0x + e2x * v0z, -e2z * v1x + e2x * v1z, fez * h + fex * h):
        return False
    if _sep(e2y * v1x - e2x * v1y, e2y * v2x - e2x * v2y, fey * h + fex * h):
        return False

    # --- box face normals ---
    if _sep(wp.min(v0x, wp.min(v1x, v2x)), wp.max(v0x, wp.max(v1x, v2x)), h):
        return False
    if _sep(wp.min(v0y, wp.min(v1y, v2y)), wp.max(v0y, wp.max(v1y, v2y)), h):
        return False
    if _sep(wp.min(v0z, wp.min(v1z, v2z)), wp.max(v0z, wp.max(v1z, v2z)), h):
        return False

    # --- triangle plane vs box ---
    nx = e0y * e1z - e0z * e1y
    ny = e0z * e1x - e0x * e1z
    nz = e0x * e1y - e0y * e1x
    zero = wp.float64(0.0)
    vminx = -h - v0x
    vmaxx = h - v0x
    if nx <= zero:
        vminx = h - v0x
        vmaxx = -h - v0x
    vminy = -h - v0y
    vmaxy = h - v0y
    if ny <= zero:
        vminy = h - v0y
        vmaxy = -h - v0y
    vminz = -h - v0z
    vmaxz = h - v0z
    if nz <= zero:
        vminz = h - v0z
        vmaxz = -h - v0z
    if nx * vminx + ny * vminy + nz * vminz > zero:
        return False
    if nx * vmaxx + ny * vmaxy + nz * vmaxz >= zero:
        return True
    return False


@wp.kernel
def voxelize_triangles_kernel(
    verts: wp.array(dtype=wp.vec3d),
    tris: wp.array(dtype=wp.int32),
    tri_id: wp.array(dtype=wp.int32),
    i_val: wp.array(dtype=wp.int32),
    jk_range: wp.array2d(dtype=wp.int32),
    grid: wp.array3d(dtype=wp.uint8),
    dx: wp.float64,
):
    # one thread per (triangle, x-slab): large triangles are spread over many threads
    w = wp.tid()
    t = tri_id[w]
    i = i_val[w]
    a = verts[tris[3 * t]]
    b = verts[tris[3 * t + 1]]
    c = verts[tris[3 * t + 2]]
    half = dx * wp.float64(0.5)
    cx = (wp.float64(i) + wp.float64(0.5)) * dx
    for j in range(jk_range[t, 0], jk_range[t, 1] + 1):
        cy = (wp.float64(j) + wp.float64(0.5)) * dx
        for k in range(jk_range[t, 2], jk_range[t, 3] + 1):
            if grid[i, j, k] == wp.uint8(0):
                cz = (wp.float64(k) + wp.float64(0.5)) * dx
                if _tri_box_overlap(cx, cy, cz, half, a, b, c):
                    grid[i, j, k] = wp.uint8(1)


# One GPU thread loops over a triangle's cells within a single x-slab; refuse (fall back to Open3D) if that
# loop would be longer than this many cells.
_WARP_VOXELIZER_MAX_SLAB_CELLS = 20_000_000


def _voxelize_triangles_warp(vertices, triangles, grid_size, dx):
    """Conservative voxelization on the lattice anchored at 0.  vertices are float64 (already translated so the
    snapped minimum is the origin).  Returns a bool array of `grid_size`, or None if a triangle slab is too large
    for the one-thread-per-slab scheme (caller falls back to Open3D)."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    t = np.ascontiguousarray(triangles, dtype=np.int32)
    n_tri = len(t)
    grid = tuple(int(s) for s in grid_size)
    if n_tri == 0:
        return np.zeros(grid, dtype=bool)
    # candidate cells per triangle: closed cell extent [i*dx, (i+1)*dx] can touch [lo, hi]  (one axis at a time)
    lo_idx = np.empty((n_tri, 3), dtype=np.int64)
    hi_idx = np.empty((n_tri, 3), dtype=np.int64)
    for ax in range(3):
        col = v[:, ax][t]
        lo_idx[:, ax] = np.maximum(np.ceil(col.min(axis=1) / dx).astype(np.int64) - 1, 0)
        hi_idx[:, ax] = np.minimum(np.floor(col.max(axis=1) / dx).astype(np.int64), grid[ax] - 1)
    n = np.maximum(hi_idx - lo_idx + 1, 0)
    if (n[:, 1] * n[:, 2]).max() > _WARP_VOXELIZER_MAX_SLAB_CELLS:
        return None
    ni = n[:, 0]
    total = int(ni.sum())
    out = wp.zeros(grid, dtype=wp.uint8, device=DEVICE)
    if total > 0:
        tri_id = np.repeat(np.arange(n_tri, dtype=np.int32), ni)
        starts = np.cumsum(ni) - ni
        i_val = (lo_idx[tri_id, 0] + (np.arange(total, dtype=np.int64) - starts[tri_id])).astype(np.int32)
        jk = np.ascontiguousarray(np.stack([lo_idx[:, 1], hi_idx[:, 1], lo_idx[:, 2], hi_idx[:, 2]], axis=1), dtype=np.int32)
        wp_v = wp.array(v, dtype=wp.vec3d, device=DEVICE)
        wp_t = wp.array(t.reshape(-1), dtype=wp.int32, device=DEVICE)
        wp.launch(
            kernel=voxelize_triangles_kernel,
            dim=total,
            inputs=[wp_v, wp_t, wp.array(tri_id, dtype=wp.int32, device=DEVICE), wp.array(i_val, dtype=wp.int32, device=DEVICE),
                    wp.array(jk, dtype=wp.int32, device=DEVICE), out, float(dx)],
            device=DEVICE,
        )
    wp.synchronize()
    return _bool(out.numpy())


_STL_TRI_DTYPE = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def _read_binary_stl(path):
    """Vectorised binary-STL reader.  Returns (vertices float64 (3N,3), triangles int32 (N,3)) as a triangle soup
    (no vertex merging, same values Open3D would read), or None if the file is not a binary STL."""
    try:
        size = os.path.getsize(path)
        if size < 84 or not str(path).lower().endswith(".stl"):
            return None
        with open(path, "rb") as fh:
            fh.seek(80)
            n = int(np.frombuffer(fh.read(4), dtype="<u4")[0])
            if size != 84 + 50 * n:
                return None  # ASCII STL (or truncated file): let Open3D handle it
            tri = np.fromfile(fh, dtype=_STL_TRI_DTYPE, count=n)
    except OSError:
        return None
    verts = tri["v"].reshape(-1, 3).astype(np.float64)
    return verts, np.arange(3 * n, dtype=np.int32).reshape(n, 3)


# Selects the surface voxelizer: "warp" (GPU, default) or "open3d" (CPU reference path).
VOXELIZER = os.environ.get("XLB_MESH_VOXELIZER", "warp")


# Voxelize an STL file (Open3D reader; GPU or Open3D voxelization)
def voxelize_stl_open3d(stl_filename, length_lbm_unit, legacy_origin=False, voxelizer=None):
    """
    Voxelize an STL file on the lattice anchored at the snapped minimum bound.

    Args:
        stl_filename (str): Path to the STL file.
        length_lbm_unit (float): Voxel size in meters.
        legacy_origin (bool): Use Open3D's own (mesh-centred) grid origin as the original code did.
        voxelizer (str): "warp" or "open3d"; default is the module-level VOXELIZER.  Legacy mode always uses Open3D.

    Returns:
        tuple: (voxel_matrix, origin, partDomain)
            - voxel_matrix: Boolean 3D array; index i covers [origin + i*dx, origin + (i+1)*dx).
            - origin: Coordinates of the grid origin (snapped to the voxel lattice).
            - partDomain: List of [max_bound, min_bound] (both snapped to the lattice).
    """
    tic = time.perf_counter()
    voxelizer = voxelizer or VOXELIZER
    use_warp = (not legacy_origin) and voxelizer == "warp"
    soup = _read_binary_stl(stl_filename) if use_warp else None  # [IMPROVED-6] ~100x faster than Open3D's STL reader
    if soup is not None:
        verts, tris = soup
        mesh = None
        if len(verts) == 0:
            raise ValueError("The mesh is empty or invalid.")
        n_vertices, n_triangles = len(verts), len(tris)
        min_bound = verts.min(axis=0)
        max_bound = verts.max(axis=0)
    else:
        mesh = o3d.io.read_triangle_mesh(stl_filename)
        if len(mesh.vertices) == 0:
            raise ValueError("The mesh is empty or invalid.")
        n_vertices, n_triangles = len(mesh.vertices), len(mesh.triangles)
        # Compute the bounds of the mesh
        min_bound = np.asarray(mesh.get_min_bound())
        max_bound = np.asarray(mesh.get_max_bound())
    if not (np.isfinite(min_bound).all() and np.isfinite(max_bound).all()):
        raise ValueError("The STL contains non-finite (NaN/inf) vertex coordinates; repair the mesh before voxelizing.")  # [IMPROVED-8]
    print(f"    Number of vertices: {n_vertices:,}")
    print(f"    Number of triangles: {n_triangles:,}")
    toc = time.perf_counter()
    print(f"    Model read in {toc - tic:0.1f} seconds")

    tic = time.perf_counter()

    # Snap bounds to voxel grid
    min_bound = np.floor(min_bound / length_lbm_unit) * length_lbm_unit
    max_bound = np.ceil(max_bound / length_lbm_unit) * length_lbm_unit

    # Compute grid size with padding to avoid index errors
    grid_size = np.ceil((max_bound - min_bound) / length_lbm_unit).astype(int) + 1  # Add 1 for padding

    # Voxelize the mesh
    if use_warp:
        if mesh is None:  # binary STL soup
            voxel_matrix = _voxelize_triangles_warp(verts - min_bound, tris, grid_size, length_lbm_unit)
        else:  # other formats read by Open3D
            voxel_matrix = _voxelize_triangles_warp(np.asarray(mesh.vertices) - min_bound, np.asarray(mesh.triangles), grid_size, length_lbm_unit)
        if voxel_matrix is not None:
            toc = time.perf_counter()
            print(f"    Grid created in {toc - tic:0.1f} seconds (GPU voxelizer)")
            return voxel_matrix, min_bound, [max_bound, min_bound]
        print("    Large triangles found; using the Open3D voxelizer.")
        if mesh is None:
            mesh = o3d.io.read_triangle_mesh(stl_filename)

    # Translate mesh to align min_bound with origin
    mesh.translate(-min_bound)

    if legacy_origin:
        voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh(mesh, voxel_size=length_lbm_unit)
    else:
        # [IMPROVED-1] Pin Open3D's lattice to the snapped origin (0 after the translation above).  The default
        # constructor instead places its first voxel centred on the mesh minimum, which is offset from the
        # snapped lattice by (min - snapped_min) - dx/2, i.e. anywhere in [-dx/2, +dx/2).
        voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
            mesh,
            voxel_size=length_lbm_unit,
            min_bound=np.zeros(3),
            max_bound=grid_size.astype(float) * length_lbm_unit,
        )
        if not np.allclose(np.asarray(voxel_grid.origin), 0.0, atol=1e-9 * max(1.0, float(np.abs(grid_size).max()) * length_lbm_unit)):
            raise RuntimeError(f"Open3D voxel grid origin {np.asarray(voxel_grid.origin)} is not the snapped origin; refusing to continue.")
    voxels = voxel_grid.get_voxels()
    voxel_indices = np.array([v.grid_index for v in voxels], dtype=int) if voxels else np.empty((0, 3), dtype=int)

    if legacy_origin:
        # Original behaviour: silently clip stray indices
        voxel_indices = np.clip(voxel_indices, [0, 0, 0], grid_size - 1)
    elif voxel_indices.size > 0 and (voxel_indices.min() < 0 or np.any(voxel_indices.max(axis=0) >= grid_size)):
        # [IMPROVED-4] never smear out-of-range voxels onto the boundary plane
        raise RuntimeError(f"Open3D returned voxel indices outside the grid {tuple(grid_size)}: min {voxel_indices.min(axis=0)}, max {voxel_indices.max(axis=0)}")

    # Create the voxel matrix
    voxel_matrix = np.zeros(grid_size, dtype=bool)
    if voxel_indices.size > 0:
        voxel_matrix[voxel_indices[:, 0], voxel_indices[:, 1], voxel_indices[:, 2]] = True

    origin = min_bound
    partDomain = [max_bound, min_bound]

    toc = time.perf_counter()
    print(f"    Grid created in {toc - tic:0.1f} seconds")

    return voxel_matrix, origin, partDomain


# Print a table of padding values for each level
def print_padding_table(padding_values):
    headers = ["Level", "X-", "X+", "Y-", "Y+", "Z-", "Z+"]
    table = [[level] + values for level, values in enumerate(padding_values)]
    print(tabulate(table, headers=headers, tablefmt="grid"))


# Generate a multi-level voxel mesh from an STL file
def makeMesh(levels, filename, voxSize, kernel, domainMultiplier, close=True, ground_refinement_level=-1, ground_voxel_height=4, downsample=-1, legacy_origin=False):
    stem = Path(filename).stem
    tic = time.perf_counter()

    # [IMPROVED-8] fail fast on arguments that previously surfaced as obscure errors much later
    if not (isinstance(levels, (int, np.integer)) and levels >= 1):
        raise ValueError(f"levels must be an integer >= 1 (got {levels!r}).")
    if not (voxSize > 0 and np.isfinite(voxSize)):
        raise ValueError(f"voxSize must be a positive finite number (got {voxSize!r}).")

    matrix, origin, partDomain = voxelize_stl_open3d(filename, voxSize, legacy_origin=legacy_origin)
    partSize = partDomain[0] - partDomain[1]

    # [IMPROVED-4] The domain minimum is the coordinate origin (the caller shifts the STL into the positive
    # octant).  Geometry more than a cell below it would be silently cropped; fail loudly instead.
    if np.any(partDomain[1] < -1.5 * voxSize):
        raise ValueError(
            f"STL extends below the domain origin (snapped minimum {partDomain[1]}); shift the geometry into the positive octant before meshing."
        )

    domainMin = np.array([0, 0, 0], float)
    domainMax = np.array(
        [
            partDomain[0][0] + (domainMultiplier["x"] * partSize[0]),
            partDomain[0][1] + (domainMultiplier["y"] * partSize[1]),
            partDomain[0][2] + (domainMultiplier["z"] * partSize[2]),
        ],
        float,
    )

    # Store original bounds
    orig_domainMin = domainMin.copy()
    orig_domainMax = domainMax.copy()

    domainSize = domainMax - domainMin

    # Calculate the smallest domain dimension
    min_domain_size = np.min(domainSize)
    threshold = min_domain_size / 8.0  # 1/8th of the smallest dimension
    ratio = threshold / voxSize

    # [IMPROVED-4] The original guard (ratio <= 0) could only fire for a zero-size domain, so an oversized
    # voxel silently collapsed to a single uniform level.  Keep the error for the degenerate domain and warn
    # (with the same fallback) for the oversized voxel.
    if ratio <= 0:
        raise ValueError("Domain has zero or negative size in at least one direction.")
    if ratio < 1:
        print(f"WARNING: voxel size {voxSize} m exceeds 1/8 of the smallest domain dimension ({min_domain_size} m); only one (uniform) level is possible.")

    # Calculate maximum allowable levels
    max_levels_allowed = max(1, int(np.floor(np.log2(ratio))) + 1)

    # Adjust levels if necessary
    if levels > max_levels_allowed:
        print(f"Reducing levels from {levels} to {max_levels_allowed} to satisfy voxel size constraint.")
        levels = max_levels_allowed

    # [IMPROVED-8] level l < levels-1 grows with kernel[l]; a short padding table used to end in a bare IndexError
    if levels > 1 and len(kernel) < levels - 1:
        raise ValueError(f"padding table has {len(kernel)} row(s) but {levels - 1} are needed for {levels} levels (one per level except the coarsest).")

    maxVoxSize = voxSize * pow(2, levels - 1)
    domainMin = np.round(domainMin / maxVoxSize) * maxVoxSize
    domainMax = np.ceil(domainMax / maxVoxSize) * maxVoxSize

    print("\n" + "=" * 100 + "\n")
    print("Meshing Configuration:")
    print(f"Model: {filename}")
    print(f"Finest level: {voxSize} meters")
    print(f"Number of levels: {levels}")
    print(f"Close islands: {close}")
    if ground_refinement_level != -1:
        print(f"Ground refinement level: {ground_refinement_level}")
    print("Adjusted domain coordinates: ", domainMin, ", ", domainMax)
    print("Voxel growth strategy:")
    # print_padding_table(padding_values)
    print("\n" + "=" * 100 + "\n")

    # [IMPROVED-4] The ground layer is a stack of level-`ground_refinement_level` cells.  Every coarser level
    # must cover it with whole cells, i.e. its thickness has to be a multiple of 2**(levels-1-ground_level).
    # The original code silently produced partially covered coarse cells (invalid hierarchy) otherwise.
    if ground_refinement_level != -1 and 0 <= ground_refinement_level < levels - 1:
        _need = 2 ** (levels - 1 - ground_refinement_level)
        if ground_voxel_height % _need != 0:
            print(f"WARNING: ground_voxel_height={ground_voxel_height} is not a multiple of {_need} (levels={levels}, ground level="
                  f"{ground_refinement_level}); the ground layer will only partially cover coarser cells. "
                  f"Use e.g. {int(np.ceil(ground_voxel_height / _need)) * _need}.")

    domainSize = domainMax - domainMin
    print("/// Make Mesh started... " + stem)
    v = voxSize

    level_data = []
    print("/// Level 0 voxel size: ", v)
    ticLevel = time.perf_counter()
    if levels == 1:
        # Calculate full domain shape
        full_shape = np.round(domainSize / voxSize).astype(int)
        df = np.ones(full_shape, dtype=bool)
        df = pad_to_even(df)  # Pad to ensure even shape
        dr = df  # [IMPROVED-7] df is not modified afterwards; the original copied the whole array here
        dOrigin = domainMin
        level_data.append((dr, v, dOrigin, 0))
    else:
        g, origin = grow_gpu(matrix, voxSize, origin, kernel[0])
        f, origin = fill_gpu(g, voxSize, origin, close)
        df, origin = crop_gpu(f, origin, domainMin, domainMax, v)
        df = pad_to_even(df)
        dOrigin = np.copy(origin)
        dr = df  # dr is the final matrix for this level  [IMPROVED-7] no copy: df is only read (d = df[::2,::2,::2]) afterwards

        level_data.append((dr, v, dOrigin, 0))
        tocLevel = time.perf_counter()
        print(f"    Level defined in {tocLevel - ticLevel:0.1f} seconds")

        ground_z = domainMin[2]

        for l in range(1, levels):
            ticLevel = time.perf_counter()
            d = df[::2, ::2, ::2]
            v = v * 2
            print("/// Level", l, "voxel size:", v)
            full_shape = np.round(domainSize / v).astype(int)

            if l < levels - 1:
                dg, dOrigin = grow_gpu(d, v, dOrigin, kernel[l])
                df_natural, dOrigin = fill_gpu(dg, v, dOrigin, close)
                df_natural, dOrigin = crop_gpu(df_natural, dOrigin, domainMin, domainMax, v)
                df_natural = pad_to_even(df_natural)
            else:
                df_natural = np.ones(tuple(full_shape), bool)
                dOrigin = domainMin

            if ground_refinement_level != -1 and l == ground_refinement_level:
                df_ground = np.zeros(tuple(full_shape), bool)
                dOrigin_ground = domainMin
                ground_z_index = int(np.round((ground_z - dOrigin_ground[2]) / v))
                # Ground Voxel Thickness
                n_thick = ground_voxel_height
                if 0 <= ground_z_index < full_shape[2]:
                    end_z = min(ground_z_index + n_thick, full_shape[2])
                    df_ground[:, :, ground_z_index:end_z] = True

                offset = np.round((dOrigin - dOrigin_ground) / v).astype(int)
                x0, y0, z0 = offset
                x1, y1, z1 = x0 + df_natural.shape[0], y0 + df_natural.shape[1], z0 + df_natural.shape[2]
                x0, y0, z0 = np.maximum([x0, y0, z0], 0)
                x1, y1, z1 = np.minimum([x1, y1, z1], full_shape)
                df = np.zeros(tuple(full_shape), bool)
                if x1 > x0 and y1 > y0 and z1 > z0:
                    df[x0:x1, y0:y1, z0:z1] = df_natural[: (x1 - x0), : (y1 - y0), : (z1 - z0)]
                df |= df_ground
                dOrigin = dOrigin_ground
            else:
                df = df_natural

            dr = remove_gpu(df, dOrigin, d, origin, v)
            level_data.append((dr, v, dOrigin, l))
            tocLevel = time.perf_counter()
            print(f"    Level defined in {tocLevel - ticLevel:0.1f} seconds")
            origin = np.copy(dOrigin)

    toc = time.perf_counter()

    print()
    print("/// Mesh Data Report")
    finest_possible_voxels = int(np.prod(domainSize / voxSize))
    total_voxels_billions = finest_possible_voxels / 1e9
    print(f"    Total domain size: {total_voxels_billions:.2f} billion voxels (full dense at {voxSize} m)")

    # [IMPROVED-7] count each level once (np.sum on a bool array is ~10x slower than count_nonzero and ran 3x per level)
    level_counts = [int(np.count_nonzero(dr)) for dr, _, _, _ in level_data]
    total_voxel_count = sum(level_counts)
    total_voxel_count_millions = total_voxel_count / 1e6
    print(f"    Total voxel count: {total_voxel_count_millions:.2f} million")

    percentage_reduction = ((finest_possible_voxels - total_voxel_count) / finest_possible_voxels) * 100 if finest_possible_voxels > 0 else 0
    print(f"    Percentage reduction: {percentage_reduction:.4f}% (vs. uniform dense grid)")

    print("    Voxel distribution per level:")
    headers = ["Level", "Voxel Size (m)", "Voxels (M)", "Percentage (%)", "Computation (%)"]
    table_data = []
    # Calculate computational work
    num_levels = len(level_data)
    comp_work = []
    for l, (dr, v, _, _) in enumerate(level_data):
        voxel_count = level_counts[l]
        # Inner iterations: finest level (l=0) has 2^(num_levels-1), coarsest (l=num_levels-1) has 2^0=1
        inner_iterations = 2 ** (num_levels - 1 - l)
        work = voxel_count * inner_iterations
        comp_work.append(work)
    total_work = sum(comp_work)
    for l, (dr, v, _, _) in enumerate(level_data):
        voxel_count = level_counts[l]
        voxel_count_millions = voxel_count / 1e6
        percentage = (voxel_count / total_voxel_count) * 100 if total_voxel_count > 0 else 0
        comp_percentage = (comp_work[l] / total_work) * 100 if total_work > 0 else 0
        table_data.append([l, v, f"{voxel_count_millions:.2f}", f"{percentage:.2f}", f"{comp_percentage:.2f}"])
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    print()

    # Downsample levels up to (and including) the given 'downsample' threshold.
    if downsample >= 0:
        print(f"Downsampling levels 0 to {downsample} for file saving; doubling their voxel sizes.")
        for i, (dr, v, dOrigin, lev) in enumerate(level_data):
            if lev <= downsample:
                dr_down = dr[::2, ::2, ::2]
                v_down = v * 2
                level_data[i] = (dr_down, v_down, dOrigin, lev)

    ##NEW SHIFT TO FIRST OCTANT
    # [IMPROVED-4] Origins must be non-negative integers in units of each level's voxel size.  The original
    # np.round(dOrigin / v) hid any misalignment; check it instead.
    shifted = []
    for dr, v, dOrigin, l in level_data:
        o = dOrigin / v
        o_int = np.round(o).astype(int)
        if not np.allclose(o, o_int, rtol=0.0, atol=1e-6):
            raise RuntimeError(f"Level {l} origin {dOrigin} is not an integer multiple of its voxel size {v} (ratio {o}).")
        if np.any(o_int < 0):
            raise RuntimeError(f"Level {l} has a negative origin index {o_int}; geometry must sit in the positive octant.")
        shifted.append((dr, int(round(v / voxSize)), o_int, l))
    level_data = shifted

    # Domain Adjustment Report
    print("/// Domain Extension Report")
    print(f"    Original domain: {orig_domainMin} to {orig_domainMax}")
    print(f"    Adjusted domain: {domainMin} to {domainMax}")

    # Calculate extensions in terms of finest voxels
    extension_pos = (domainMax - orig_domainMax) / voxSize
    extension_neg = (orig_domainMin - domainMin) / voxSize

    print("    Extension in positive directions (in finest voxels):")
    print(f"     +x: {extension_pos[0]:.2f}")
    print(f"     +y: {extension_pos[1]:.2f}")
    print(f"     +z: {extension_pos[2]:.2f}")
    print("    Extension in negative directions (in finest voxels):")
    print(f"     -x: {extension_neg[0]:.2f}")
    print(f"     -y: {extension_neg[1]:.2f}")
    print(f"     -z: {extension_neg[2]:.2f}")
    print()

    print("/// Level Shapes Report")
    headers = ["Level", "Shape", "Origin"]
    table_data = []
    for l, (dr, _, dOrigin, _) in enumerate(level_data):
        shape_str = f"({dr.shape[0]}, {dr.shape[1]}, {dr.shape[2]})"
        origin_str = f"({dOrigin[0]}, {dOrigin[1]}, {dOrigin[2]})"
        table_data.append([l, shape_str, origin_str])
    print(tabulate(table_data, headers=headers, tablefmt="grid"))

    print(f"/// Mesh Generation Complete in {toc - tic:0.2f} seconds")
    print()

    return level_data


# Calculate convolution kernels based on padding values
def calculate_kernel(padding_values):
    kernels = []
    for level, values in enumerate(padding_values):
        # [IMPROVED-8] negative entries produced a silently wrong (negative-slice) kernel and floats crashed np.zeros
        if len(values) != 6:
            raise ValueError(f"padding row {level} must have 6 entries [xn, xp, yn, yp, zn, zp] (got {len(values)}).")
        clean = []
        for q in values:
            if float(q) != int(q) or int(q) < 0:
                raise ValueError(f"padding row {level} = {list(values)}: entries must be non-negative whole numbers.")
            clean.append(int(q))
        xn, xp, yn, yp, zn, zp = clean
        x_dim = max(xp, xn) * 2 + 1
        y_dim = max(yp, yn) * 2 + 1
        z_dim = max(zp, zn) * 2 + 1
        ones_x = xp + xn + 1
        ones_y = yp + yn + 1
        ones_z = zp + zn + 1
        mid_x = (x_dim - 1) // 2
        x1 = mid_x - xp
        x2 = x_dim - (mid_x - xn)
        mid_y = (y_dim - 1) // 2
        y1 = mid_y - yp
        y2 = y_dim - (mid_y - yn)
        mid_z = (z_dim - 1) // 2
        z1 = mid_z - zp
        z2 = z_dim - (mid_z - zn)
        kernel = np.zeros((x_dim, y_dim, z_dim), bool)
        kernel[x1:x2, y1:y2, z1:z2] = np.ones((x2 - x1, y2 - y1, z2 - z1), bool)
        kernels.append(kernel)
    return kernels
