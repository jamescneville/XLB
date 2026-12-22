"""
Wall distance near wall-modelled surfaces, for the near-wall mixing length of the multires stepper.

The distance (in voxels of each level) is written into the ``normal_distance`` field of the interior fluid cells
(bc_mask == 0), which the boundary conditions never read there. Wall-modelled boundary cells already hold their
wall distance in that field (HybridBC with a wall model: mesh distance y_b) or have a fixed one (GroundWallModelBC:
half a voxel). The distance spreads from those cells by a chamfer relaxation over the 26 neighbours on the same
level, ``n_iter`` times, so cells further than about ``n_iter`` voxels from a wall-modelled surface keep ``big``.
The geometry is static, so this runs once at setup.
"""

from typing import Any

import neon
import warp as wp


def compute_wall_distance(grid, bc_mask, normal_distance, car_wm_ids, ground_wm_ids, store_precision, n_iter=10, big=1.0e3):
    """Fill normal_distance of interior fluid cells with the distance (voxels) to the nearest wall-modelled cell."""
    store_dtype = store_precision.wp_dtype
    car_ids = tuple(int(i) for i in car_wm_ids)
    ground_ids = tuple(int(i) for i in ground_wm_ids)
    big_v = float(big)

    tmp_a = grid.create_field(cardinality=1, dtype=store_precision)
    tmp_b = grid.create_field(cardinality=1, dtype=store_precision)

    @wp.func
    def is_car(bid: Any):
        r = wp.bool(False)
        for i in range(wp.static(len(car_ids))):
            if bid == wp.uint8(wp.static(car_ids[i])):
                r = wp.bool(True)
        return r

    @wp.func
    def is_ground(bid: Any):
        r = wp.bool(False)
        for i in range(wp.static(len(ground_ids))):
            if bid == wp.uint8(wp.static(ground_ids[i])):
                r = wp.bool(True)
        return r

    @neon.Container.factory(name="WallDistanceInit")
    def container_init(bc_mask_fd: Any, nd_fd: Any, a_fd: Any, level: int):
        def launcher(loader: neon.Loader):
            loader.set_mres_grid(bc_mask_fd.get_grid(), level)
            bc_pn = loader.get_mres_read_handle(bc_mask_fd)
            nd_pn = loader.get_mres_read_handle(nd_fd)
            a_pn = loader.get_mres_write_handle(a_fd)

            @wp.func
            def kernel(index: Any):
                bid = wp.neon_read(bc_pn, index, 0)
                d = float(big_v)
                if is_car(bid):
                    d = float(wp.neon_read(nd_pn, index, 0))
                if is_ground(bid):
                    d = float(0.5)
                wp.neon_write(a_pn, index, 0, store_dtype(d))

            loader.declare_kernel(kernel)

        return launcher

    @neon.Container.factory(name="WallDistanceRelax")
    def container_relax(bc_mask_fd: Any, a_fd: Any, b_fd: Any, level: int):
        def launcher(loader: neon.Loader):
            loader.set_mres_grid(bc_mask_fd.get_grid(), level)
            bc_pn = loader.get_mres_read_handle(bc_mask_fd)
            a_pn = loader.get_mres_read_handle(a_fd)
            b_pn = loader.get_mres_write_handle(b_fd)

            @wp.func
            def kernel(index: Any):
                bid = wp.neon_read(bc_pn, index, 0)
                d = float(wp.neon_read(a_pn, index, 0))
                if bid == wp.uint8(0):
                    for i in range(3):
                        for j in range(3):
                            for k in range(3):
                                dx = i - 1
                                dy = j - 1
                                dz = k - 1
                                if dx != 0 or dy != 0 or dz != 0:
                                    has = wp.bool(False)
                                    ngh = wp.neon_ngh_idx(wp.int8(dx), wp.int8(dy), wp.int8(dz))
                                    v = wp.neon_read_ngh(a_pn, index, ngh, 0, store_dtype(big_v), has)
                                    if has:
                                        step = wp.sqrt(float(dx * dx + dy * dy + dz * dz))
                                        d = wp.min(d, float(v) + step)
                wp.neon_write(b_pn, index, 0, store_dtype(d))

            loader.declare_kernel(kernel)

        return launcher

    @neon.Container.factory(name="WallDistanceStore")
    def container_store(bc_mask_fd: Any, a_fd: Any, nd_fd: Any, level: int):
        def launcher(loader: neon.Loader):
            loader.set_mres_grid(bc_mask_fd.get_grid(), level)
            bc_pn = loader.get_mres_read_handle(bc_mask_fd)
            a_pn = loader.get_mres_read_handle(a_fd)
            nd_pn = loader.get_mres_write_handle(nd_fd)

            @wp.func
            def kernel(index: Any):
                bid = wp.neon_read(bc_pn, index, 0)
                if bid == wp.uint8(0):
                    wp.neon_write(nd_pn, index, 0, wp.neon_read(a_pn, index, 0))

            loader.declare_kernel(kernel)

        return launcher

    rt = neon.Container.ContainerRuntime.neon
    for level in range(grid.count_levels):
        container_init(bc_mask, normal_distance, tmp_a, level).run(0, container_runtime=rt)
        a, b = tmp_a, tmp_b
        for _ in range(n_iter):
            container_relax(bc_mask, a, b, level).run(0, container_runtime=rt)
            a, b = b, a
        container_store(bc_mask, a, normal_distance, level).run(0, container_runtime=rt)
    wp.synchronize()
