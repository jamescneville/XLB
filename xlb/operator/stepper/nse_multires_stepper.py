"""
Multi-Resolution Navier-Stokes Stepper for the NEON Backend

This module implements the multi-resolution LBM stepper using Warp kernels on the
Neon multi-GPU runtime. It uses several programming patterns specific to Warp's
compile-time code generation model.

Compile-Time Specialization Pattern
-----------------------------------
Warp's @wp.func decorator traces Python code at kernel compilation time, not runtime.
This means runtime boolean parameters cause Warp to emit branching code for both paths,
increasing register pressure even when only one path is ever taken.

To generate optimized, branch-free kernels, we use a **factory pattern** that captures
boolean configuration at function-definition time:

    def make_specialized_func(do_feature: bool):
        @wp.func
        def impl(...):
            if wp.static(do_feature):  # Evaluated at compile time
                # This code is only emitted when do_feature=True
                ...
            else:
                # This code is only emitted when do_feature=False
                ...
        return impl

    # Generate specialized variants
    func_with_feature = make_specialized_func(do_feature=True)
    func_without_feature = make_specialized_func(do_feature=False)

The `wp.static()` call evaluates its argument during Warp's tracing phase. Since
`do_feature` is a Python bool captured in the closure, Warp sees a constant and
eliminates the dead branch entirely.

This pattern is used for:
- `apply_bc_post_streaming` / `apply_bc_post_collision`: Specialized BC application
  for streaming vs collision implementation steps
- `collide_bc_accum` / `collide_simple`: Collision pipeline variants with/without
  BC application and multi-resolution accumulation

Closure Capture for Self Attributes
-----------------------------------
Warp cannot resolve `self.X` in plain assignments inside @wp.func bodies (e.g.,
`_c = self.velocity_set.c` fails with "Invalid external reference type"). However,
it can resolve `self.X` in:
- Function call contexts: `self.stream.neon_functional(...)`
- Range arguments: `range(self.velocity_set.q)`
- Type casts: `self.compute_dtype(0)`

For other uses, we pre-capture attributes at the Python level before defining the
@wp.func, making them available as simple closure variables:

    _c = self.velocity_set.c  # Captured in Python scope

    @wp.func
    def my_kernel(...):
        # Use _c directly — Warp sees it as a closure variable
        direction = wp.neon_ngh_idx(wp.int8(_c[0, l]), ...)

Cell Type Constants
-------------------
Cell types are defined in `xlb.cell_type`:
- BC_SFV (254): Simple Fluid Voxel — no BC, no explosion/coalescence
- BC_SOLID (255): Solid obstacle voxel
- BC_NONE (0): Regular fluid voxel with potential BCs or multi-res interactions
"""

import nvtx
import warp as wp
from typing import Any

from xlb import DefaultConfig
from xlb.compute_backend import ComputeBackend
from xlb.precision_policy import Precision
from xlb.operator import Operator
from xlb.operator.stream import Stream
from xlb.operator.collision import BGK, KBC, SmagorinskyLESBGK, SmagorinskyLESKBC
from xlb.operator.equilibrium import MultiresQuadraticEquilibrium
from xlb.operator.macroscopic import MultiresMacroscopic
from xlb.operator.stepper import Stepper
from xlb.operator.boundary_condition.boundary_condition import ImplementationStep
from xlb.operator.boundary_condition.boundary_condition_registry import boundary_condition_registry
from xlb.operator.collision import ForcedCollision
from xlb.helper import check_bc_overlaps
from xlb.operator.boundary_masker import (
    MeshVoxelizationMethod,
    MultiresMeshMaskerAABB,
    MultiresMeshMaskerAABBClose,
    MultiresIndicesBoundaryMasker,
    MultiresMeshMaskerRay,
    MultiresMeshMaskerTrapped,
)
from xlb.operator.boundary_condition.helper_functions_bc import MultiresEncodeAuxiliaryData
from xlb.cell_type import BC_NONE, BC_SFV, BC_SOLID

"""
SFV = Simple Fluid Voxel: a fluid voxel that is not a BC nor is involved in explosion or coalescence
CFV = Complex Fluid Voxel: a fluid voxel that is not a SFV
"""


class MultiresIncompressibleNavierStokesStepper(Stepper):
    """Multi-resolution incompressible Navier-Stokes stepper for the Neon backend.

    Implements the full LBM step (stream, collide, boundary conditions) across
    a hierarchy of grid levels using Neon containers.  Each container is a
    compile-time specialized Warp kernel wrapped in a Neon execution-graph
    node.

    The stepper supports several performance optimization strategies (see
    :class:`MresPerfOptimizationType`):

    * **NAIVE_COLLIDE_STREAM** — separate collide and stream containers at
      every level.
    * **FUSION_AT_FINEST** — fused stream+collide at the finest level.
    * **FUSION_AT_FINEST_SFV** — additionally splits SFV / CFV voxels at
      the finest level for reduced branching.
    * **FUSION_AT_FINEST_SFV_ALL** — SFV / CFV splitting at all levels.

    Parameters
    ----------
    grid : NeonMultiresGrid
        The multi-resolution grid.
    boundary_conditions : list of BoundaryCondition
        Boundary conditions to apply.
    collision_type : str
        Collision operator type: ``"BGK"`` or ``"KBC"`` or ``"SmagorinskyLESBGK"`` or ``"SmagorinskyLESKBC"``.
    forcing_scheme : str
        Forcing scheme name (only used when *force_vector* is given).
    force_vector : array-like, optional
        External body force vector.
    """

    def __init__(
        self,
        grid,
        boundary_conditions=[],
        collision_type="BGK",
        forcing_scheme="exact_difference",
        force_vector=None,
        smagorinsky_constant = 0.0
    ):
        super().__init__(grid, boundary_conditions)

        # Construct the collision operator
        self._collision_requires_macro = wp.bool(False)
        if collision_type == "BGK":
            self.collision = BGK(self.velocity_set, self.precision_policy, self.compute_backend)
        elif collision_type == "KBC":
            self.collision = KBC(self.velocity_set, self.precision_policy, self.compute_backend)
        elif collision_type == "SmagorinskyLESBGK":
            self.collision = SmagorinskyLESBGK(self.velocity_set, self.precision_policy, self.compute_backend)
        elif collision_type == "SmagorinskyLESKBC":
            self.collision = SmagorinskyLESKBC(self.velocity_set, self.precision_policy, self.compute_backend, smagorinsky_constant)
            self._collision_requires_macro = wp.bool(True)

        if force_vector is not None:
            self.collision = ForcedCollision(collision_operator=self.collision, forcing_scheme=forcing_scheme, force_vector=force_vector)

        # Construct the operators
        self.stream = Stream(self.velocity_set, self.precision_policy, self.compute_backend)
        self.equilibrium = MultiresQuadraticEquilibrium(self.velocity_set, self.precision_policy, self.compute_backend)
        self.macroscopic = MultiresMacroscopic(self.velocity_set, self.precision_policy, self.compute_backend)

    def prepare_fields(self, rho, u, initializer=None):
        import neon

        """Prepare the fields required for the stepper.

        Args:
            initializer: Optional operator to initialize the distribution functions.
                        If provided, it should be a callable that takes (grid, velocity_set,
                        precision_policy, compute_backend) as arguments and returns initialized f_0.
                        If None, default equilibrium initialization is used with rho=1 and u=0.

        Returns:
            Tuple of (f_0, f_1, bc_mask, missing_mask):
                - f_0: Initial distribution functions
                - f_1: Copy of f_0 for double-buffering
                - bc_mask: Boundary condition mask indicating which BC applies to each node
                - missing_mask: Mask indicating which populations are missing at boundary nodes
        """

        f_0 = self.grid.create_field(
            cardinality=self.velocity_set.q, dtype=self.precision_policy.store_precision, neon_memory_type=neon.MemoryType.device()
        )

        f_1 = self.grid.create_field(
            cardinality=self.velocity_set.q, dtype=self.precision_policy.store_precision, neon_memory_type=neon.MemoryType.device()
        )

        missing_mask = self.grid.create_field(cardinality=self.velocity_set.q, dtype=Precision.UINT8)
        bc_mask = self.grid.create_field(cardinality=1, dtype=Precision.UINT8)
        normal_vector = self.grid.create_field(cardinality=self.velocity_set.d, dtype=self.precision_policy.store_precision)
        normal_distance = self.grid.create_field(cardinality=1, dtype=self.precision_policy.store_precision)

        for level in range(self.grid.count_levels):
            f_1.copy_from_run(level, f_0, 0)

        # Process boundary conditions and update masks
        f_1, bc_mask, missing_mask,  normal_vector, normal_distance= self._process_boundary_conditions(self.boundary_conditions, f_1, bc_mask, missing_mask, normal_vector, normal_distance)
        # Initialize auxiliary data if needed
        f_1 = self._initialize_auxiliary_data(self.boundary_conditions, f_1, bc_mask, missing_mask)

        # Initialize distribution functions if initializer is provided
        if initializer is not None:
            # Refer to xlb.helper.initializers for available initializers
            f_0 = initializer(bc_mask, f_0)
        else:
            from xlb.helper.initializers import initialize_multires_eq

            f_0 = initialize_multires_eq(f_0, self.grid, self.velocity_set, self.precision_policy, self.compute_backend, rho=rho, u=u)

        return f_0, f_1, bc_mask, missing_mask, normal_vector, normal_distance

    def prepare_coalescence_count(self, coalescence_factor, bc_mask):
        """Precompute coalescence weighting factors for multi-resolution streaming.

        For each non-halo voxel at every level, this method accumulates
        the number of spatial finer-neighbour contributors for each population
        direction, then stores the reciprocal count.  Production restriction
        uses only the final fine substep of each 2:1 subcycled interval, so the
        normalization is 1/N rather than the former 1/(2N).

        Parameters
        ----------
        coalescence_factor : field
            Multi-resolution field to store the per-direction coalescence
            weights (modified in-place).
        bc_mask : field
            Boundary-condition mask used to skip solid voxels.
        """
        import neon

        lattice_central_index = self.velocity_set.center_index
        # The rest-direction skips below rely on the rest direction being index 0.
        assert lattice_central_index == 0, (
            f"expected the rest direction at index 0, got {lattice_central_index}; "
            "the `range(1, q)` loops in this module assume it"
        )
        num_levels = coalescence_factor.get_grid().num_levels

        @neon.Container.factory(name="sum_kernel_by_level")
        def sum_kernel_by_level(level):
            def ll_coalescence_count(loader: neon.Loader):
                loader.set_mres_grid(coalescence_factor.get_grid(), level)

                coalescence_factor_pn = loader.get_mres_write_handle(coalescence_factor)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask)

                _c = self.velocity_set.c
                _w = self.velocity_set.w

                @wp.func
                def cl_collide_coarse(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id == wp.uint8(BC_SOLID):
                        return
                    if not wp.neon_has_child(coalescence_factor_pn, index):
                        for l in range(self.velocity_set.q):
                            if level < num_levels - 1:
                                push_direction = wp.neon_ngh_idx(wp.int8(_c[0, l]), wp.int8(_c[1, l]), wp.int8(_c[2, l]))
                                val = self.store_dtype(1)
                                wp.neon_mres_lbm_store_op(coalescence_factor_pn, index, l, push_direction, val)

                loader.declare_kernel(cl_collide_coarse)

            return ll_coalescence_count

        for level in range(num_levels):
            sum_kernel = sum_kernel_by_level(level)
            sum_kernel.run(0)

        @neon.Container.factory(name="sum_kernel_by_level")
        def invert_count(level):
            def loading(loader: neon.Loader):
                loader.set_mres_grid(coalescence_factor.get_grid(), level)

                coalescence_factor_pn = loader.get_mres_write_handle(coalescence_factor)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask)

                _c = self.velocity_set.c
                _w = self.velocity_set.w

                @wp.func
                def compute(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id == wp.uint8(BC_SOLID):
                        return

                    if wp.neon_has_child(coalescence_factor_pn, index):
                        # we are a halo cell so we just exit
                        return

                    # NOTE: the rest direction (index 0) is skipped by starting at 1 rather
                    # than by `continue`. A `continue` stops Warp unrolling this loop, which
                    # makes the vec_t<27> writes below runtime-indexed and forces the vector
                    # into local memory. Same arithmetic, same order.
                    for l in range(1, self.velocity_set.q):

                        pull_direction = wp.neon_ngh_idx(wp.int8(-_c[0, l]), wp.int8(-_c[1, l]), wp.int8(-_c[2, l]))

                        has_ngh_at_same_level = wp.bool(False)
                        coalescence_factor = self.compute_dtype(
                            wp.neon_read_ngh(coalescence_factor_pn, index, pull_direction, l, self.store_dtype(0), has_ngh_at_same_level)
                        )

                        if not wp.neon_has_finer_ngh(coalescence_factor_pn, index, pull_direction):
                            pass
                        else:
                            # Finer neighbour exists in the pull direction (opposite of l).
                            # Read from the halo sitting on top of that finer neighbour.
                            if has_ngh_at_same_level:
                                # Finer ngh in pull direction: YES
                                # Same-level ngh:              YES
                                # Compute coalescence factor
                                if coalescence_factor > self.compute_dtype(0):
                                    coalescence_factor = self.compute_dtype(1) / coalescence_factor
                                    wp.neon_write(coalescence_factor_pn, index, l, self.store_dtype(coalescence_factor))

                loader.declare_kernel(compute)

            return loading

        for level in range(num_levels):
            sum_kernel = invert_count(level)
            sum_kernel.run(0)
        return

    @classmethod
    def _process_boundary_conditions(cls, boundary_conditions, f_1, bc_mask, missing_mask, normal_vector, normal_distance):
        """Process boundary conditions and update boundary masks."""

        # Check for boundary condition overlaps
        # TODO! check_bc_overlaps(boundary_conditions, DefaultConfig.velocity_set.d, DefaultConfig.default_backend)

        # Create boundary maskers
        indices_masker = MultiresIndicesBoundaryMasker(
            velocity_set=DefaultConfig.velocity_set,
            precision_policy=DefaultConfig.default_precision_policy,
            compute_backend=DefaultConfig.default_backend,
        )

        # Split boundary conditions by type
        bc_with_vertices = [bc for bc in boundary_conditions if bc.mesh_vertices is not None]
        bc_with_indices = [bc for bc in boundary_conditions if bc.indices is not None]

        # Process indices-based boundary conditions
        if bc_with_indices:
            bc_mask, missing_mask = indices_masker(bc_with_indices, bc_mask, missing_mask)

        # Process mesh-based boundary conditions for 3D
        if DefaultConfig.velocity_set.d == 3 and bc_with_vertices:
            for bc in bc_with_vertices:
                if bc.voxelization_method.id is MeshVoxelizationMethod("AABB").id:
                    mesh_masker = MultiresMeshMaskerAABB(
                        velocity_set=DefaultConfig.velocity_set,
                        precision_policy=DefaultConfig.default_precision_policy,
                        compute_backend=DefaultConfig.default_backend,
                    )
                elif bc.voxelization_method.id is MeshVoxelizationMethod("RAY").id:
                    mesh_masker = MultiresMeshMaskerRay(
                        velocity_set=DefaultConfig.velocity_set,
                        precision_policy=DefaultConfig.default_precision_policy,
                        compute_backend=DefaultConfig.default_backend,
                    )
                elif bc.voxelization_method.id is MeshVoxelizationMethod("AABB_CLOSE").id:
                    mesh_masker = MultiresMeshMaskerAABBClose(
                        velocity_set=DefaultConfig.velocity_set,
                        precision_policy=DefaultConfig.default_precision_policy,
                        compute_backend=DefaultConfig.default_backend,
                        close_voxels=bc.voxelization_method.options.get("close_voxels"),
                    )
                else:
                    raise ValueError(f"Unsupported voxelization method for multi-res: {bc.voxelization_method}")
                # Apply the mesh masker to the boundary condition
                f_1, bc_mask, missing_mask, normal_vector, normal_distance = mesh_masker(bc, f_1, bc_mask, missing_mask, normal_vector, normal_distance)

            # Run Trapped Masker looking for sandwich voxels
            trapped_masker = MultiresMeshMaskerTrapped(
                    velocity_set=DefaultConfig.velocity_set,
                    precision_policy=DefaultConfig.default_precision_policy,
                    compute_backend=DefaultConfig.default_backend,
            )
            
            f_1, bc_mask, missing_mask = trapped_masker(bc_with_vertices[0], f_1, bc_mask, missing_mask)



        return f_1, bc_mask, missing_mask, normal_vector, normal_distance

    @staticmethod
    def _initialize_auxiliary_data(boundary_conditions, f_1, bc_mask, missing_mask):
        """Initialize auxiliary data for boundary conditions that require it."""
        for bc in boundary_conditions:
            if bc.needs_aux_init and not bc.is_initialized_with_aux_data:
                # Create the encoder operator for storing the auxiliary data
                encode_auxiliary_data = MultiresEncodeAuxiliaryData(
                    bc.id,
                    bc.num_of_aux_data,
                    bc.profile,
                    velocity_set=bc.velocity_set,
                    precision_policy=bc.precision_policy,
                    compute_backend=bc.compute_backend,
                )

                # Encode the auxiliary data in f_1
                f_1 = encode_auxiliary_data(f_1, bc_mask, missing_mask, stream=0)
                bc.is_initialized_with_aux_data = True
        return f_1

    def _construct_neon(self):
        import neon

        # Pre-capture self attributes that Warp cannot resolve inside @wp.func bodies.
        # Warp rejects `self` as an "Invalid external reference type" when it appears
        # in a plain assignment (e.g. `_c = self.velocity_set.c`).  Capturing here
        # makes these values available as simple closure variables.
        lattice_central_index = self.velocity_set.center_index
        assert lattice_central_index == 0, "rest direction must be index 0"
        _f_vec = wp.vec(self.velocity_set.q, dtype=self.compute_dtype)
        _missing_mask_vec = wp.vec(self.velocity_set.q, dtype=wp.uint8)
        _opp_indices = self.velocity_set.opp_indices
        _c = self.velocity_set.c

        # The deterministic restriction accumulator is always an int64 mField.
        #
        # FP32 uses a 2^48 fixed-point scale.  The conversion is performed in
        # FP64 natively, so ordinary LBM FP32 populations retain all of their
        # stored mantissa bits.  This removes the repeatable per-population
        # quantization bias introduced by the former int32/2^27 path.
        #
        # FP64 keeps the 2^59 path.  Both variants are selected at Warp compile
        # time and use the same int64 accumulator topology.
        _restriction_accumulator_zero = wp.int64(0)
        if self.precision_policy.store_precision == Precision.FP32:
            _restriction_is_fp32 = True
        elif self.precision_policy.store_precision == Precision.FP64:
            _restriction_is_fp32 = False
        else:
            raise ValueError(
                "deterministic fine-to-coarse restriction requires FP32 or FP64 "
                "population storage; Neon multires FP16 storage is not supported"
            )

        # Read the list of bc_to_id created upon instantiation
        bc_to_id = boundary_condition_registry.bc_to_id

        # Gather IDs of ExtrapolationOutflowBC boundary conditions
        extrapolation_outflow_bc_ids = []
        for bc_name, bc_id in bc_to_id.items():
            if bc_name.startswith("ExtrapolationOutflowBC"):
                extrapolation_outflow_bc_ids.append(bc_id)
        has_extrapolation_outflow = len(extrapolation_outflow_bc_ids) > 0
        # Gather IDs of HybridBC boundary conditions
        hybrid_bc_ids = []
        for bc_name, bc_id in bc_to_id.items():
            if bc_name.startswith("HybridBC"):
                hybrid_bc_ids.append(bc_id)
        # Gather IDs of GroundWallModelBC boundary conditions (wall-modelled tunnel floor)
        ground_wall_model_bc_ids = []
        for bc_name, bc_id in bc_to_id.items():
            if bc_name.startswith("GroundWallModelBC"):
                ground_wall_model_bc_ids.append(bc_id)

        
        # Factory for apply_bc: generates compile-time specialized variants
        def make_apply_bc(is_post_streaming: bool, f0_is_pre_stream_source: bool = False):
            @wp.func
            def apply_bc_impl(
                index: Any,
                timestep: Any,
                _boundary_id: Any,
                _missing_mask: Any,
                f_0: Any,
                f_1: Any,
                extrap_aux_pn: Any,
                f_pre: Any,
                f_post: Any,
                _rho: Any,
                _u: Any,
                _relax:Any,
                _nu_t: Any,
                _norm_vec_pn: Any,
                _norm_dist_pn: Any,
            ):
                f_result = f_post

                for i in range(wp.static(len(self.boundary_conditions))):
                    if wp.static(is_post_streaming):
                        if wp.static(self.boundary_conditions[i].implementation_step == ImplementationStep.STREAMING):
                            if wp.static(self.boundary_conditions[i].id in extrapolation_outflow_bc_ids):
                                if _boundary_id == wp.static(self.boundary_conditions[i].id):
                                    f_result = wp.static(self.boundary_conditions[i].neon_multires_functional)(
                                        index, timestep, _missing_mask, f_0, f_1, f_pre, f_post, extrap_aux_pn
                                    )
                            elif wp.static(self.boundary_conditions[i].id in hybrid_bc_ids):
                                if _boundary_id == wp.static(self.boundary_conditions[i].id):
                                    f_result = wp.static(self.boundary_conditions[i].neon_functional)(
                                        index, timestep, _missing_mask, f_0, f_1, f_pre, f_post, _rho, _u, _relax, _nu_t, _norm_vec_pn, _norm_dist_pn, wp.bool(True))
                            elif wp.static(self.boundary_conditions[i].id in ground_wall_model_bc_ids):
                                # GroundWallModelBC reads no mesh normal/distance; it writes its wall eddy viscosity to nu_t
                                if _boundary_id == wp.static(self.boundary_conditions[i].id):
                                    f_result = wp.static(self.boundary_conditions[i].neon_functional)(
                                        index, timestep, _missing_mask, f_0, f_1, f_pre, f_post, _rho, _u, _nu_t)
                            else:
                                if _boundary_id == wp.static(self.boundary_conditions[i].id):
                                    f_result = wp.static(self.boundary_conditions[i].neon_functional)(
                                        index, timestep, _missing_mask, f_0, f_1, f_pre, f_post
                                    )
                    else:
                        if wp.static(self.boundary_conditions[i].implementation_step == ImplementationStep.COLLISION):
                            if _boundary_id == wp.static(self.boundary_conditions[i].id):
                                f_result = wp.static(self.boundary_conditions[i].neon_functional)(
                                    index, timestep, _missing_mask, f_0, f_1, f_pre, f_post
                                )
                        if wp.static(self.boundary_conditions[i].id in extrapolation_outflow_bc_ids):
                            if _boundary_id == wp.static(self.boundary_conditions[i].id):
                                if wp.static(f0_is_pre_stream_source):
                                    f_result = wp.static(self.boundary_conditions[i].assemble_auxiliary_data_multires)(
                                        index, timestep, _missing_mask, f_0, f_1, f_pre, f_post, extrap_aux_pn, wp.int32(1)
                                    )
                                else:
                                    f_result = wp.static(self.boundary_conditions[i].assemble_auxiliary_data_multires)(
                                        index, timestep, _missing_mask, f_0, f_1, f_pre, f_post, extrap_aux_pn, wp.int32(0)
                                    )
                return f_result

            return apply_bc_impl

        # Compile-time specialized BC application variants.  Extrapolation
        # auxiliary assembly needs to know what f_0 represents; level alone is
        # insufficient because NAIVE_COLLIDE_STREAM is split even at level 0.
        apply_bc_post_streaming = make_apply_bc(is_post_streaming=True)
        apply_bc_post_collision_split = make_apply_bc(
            is_post_streaming=False, f0_is_pre_stream_source=False
        )
        apply_bc_post_collision_fused = make_apply_bc(
            is_post_streaming=False, f0_is_pre_stream_source=True
        )

        @wp.func
        def neon_get_thread_data(
            f0_pn: Any,
            missing_mask_pn: Any,
            index: Any,
        ):
            # Read thread data for populations
            _f0_thread = _f_vec()
            _missing_mask = _missing_mask_vec()
            for l in range(self.velocity_set.q):
                # q-sized vector of pre-streaming populations
                _f0_thread[l] = self.compute_dtype(wp.neon_read(f0_pn, index, l))
                _missing_mask[l] = wp.neon_read(missing_mask_pn, index, l)

            return _f0_thread, _missing_mask

        @wp.func
        def neon_get_f0(
            f0_pn: Any,
            index: Any,
        ):
            """Read only the local populations for paths that never use missing_mask."""
            _f0_thread = _f_vec()
            for l in range(self.velocity_set.q):
                _f0_thread[l] = self.compute_dtype(wp.neon_read(f0_pn, index, l))
            return _f0_thread

        @wp.func
        def neon_apply_aux_recovery_bc(
            index: Any,
            _boundary_id: Any,
            _missing_mask: Any,
            f_0_pn: Any,
            f_1_pn: Any,
        ):
            # Note:
            # In XLB, the BC auxiliary data (e.g. prescribed values of pressure or normal velocity) are stored in (i) central index of f_1 and/or
            # (ii) missing directions of f_1. Some BCs may or may not need all these available storage space. This function checks whether
            # the BC needs recovery of auxiliary data and then recovers the information for the next iteration (due to buffer swapping) by
            # writting the values of f_1 into f_0.

            # Unroll the loop over boundary conditions
            for i in range(wp.static(len(self.boundary_conditions))):
                if wp.static(self.boundary_conditions[i].needs_aux_recovery):
                    if _boundary_id == wp.static(self.boundary_conditions[i].id):
                        for l in range(self.velocity_set.q):
                            # Perform the swapping of data
                            if l == lattice_central_index:
                                # (i) Recover the values stored in the central index of f_1
                                _f1_thread = wp.neon_read(f_1_pn, index, l)
                                wp.neon_write(f_0_pn, index, l, self.store_dtype(_f1_thread))
                            elif _missing_mask[l] == wp.uint8(1):
                                # (ii) Recover the values stored in the missing directions of f_1
                                _f1_thread = wp.neon_read(f_1_pn, index, _opp_indices[l])
                                wp.neon_write(f_0_pn, index, _opp_indices[l], self.store_dtype(_f1_thread))

        # Factory for neon_collide_pipeline: generates compile-time specialized variants.
        # Restriction uses raw-last semantics: only the final fine substep of
        # each adjacent-level interval writes to the coarser accumulator.
        # Near-wall collision (car and ground wall models). Wall-modelled voxels are 1 to 2 decades coarser than the viscous
        # sublayer, so next to them the collision uses two wall-model inputs (see SmagorinskyLESKBC.functional_l2):
        #  * Mixing length: within _MIXLEN_YCUT voxels of a wall-modelled surface the SGS length is at least
        #    kappa * min(y, _MIXLEN_YMAX), y = wall distance in voxels (normal_distance, filled for interior fluid
        #    voxels by xlb/helper/wall_distance.py; the wall voxel's own distance on the car). This is the hybrid
        #    RANS/LES form l = min(kappa y, C Delta) with C = kappa: kappa * y is the log-layer mixing length.
        #  * Wall eddy viscosity: on wall-modelled voxels the relaxation time is at least 1/omega + 3 nu_t, with
        #    nu_t = kappa u_tau y_b read from the nu_t field (written by HybridBC).
        _MIXLEN_YMAX = 1.0  # mixing-length cap, voxels
        _MIXLEN_YCUT = 8.0  # mixing length applies within this wall distance, voxels

        def _car_wm_ids():
            from xlb.operator.boundary_condition import HybridBC
            return tuple(int(bc.id) for bc in self.boundary_conditions if isinstance(bc, HybridBC) and getattr(bc, "use_wall_model", False))

        def _gnd_wm_ids():
            from xlb.operator.boundary_condition import GroundWallModelBC
            return tuple(int(bc.id) for bc in self.boundary_conditions if isinstance(bc, GroundWallModelBC))

        def make_collide_pipeline(do_bc: bool, do_accumulation: bool, f0_is_pre_stream_source: bool = False):
            @wp.func
            def collide_pipeline_impl(
                index: Any,
                timestep: Any,
                _boundary_id: Any,
                _missing_mask: Any,
                f_0_pn: Any,
                f_1_pn: Any,
                extrap_aux_pn: Any,
                _f_post_stream: Any,
                omega: Any,
                num_levels: int,
                level: int,
                restriction_accumulator_pn: Any,
                _rho0_pn: Any,
                _u0_pn: Any,
                _rho1_pn: Any,
                _u1_pn: Any,
                _relax_pn: Any,
                _nu_t_pn: Any,
                _norm_vec_pn: Any,
                _norm_dist_pn: Any,
            ):
                _rho, _u = self.macroscopic.neon_functional(_f_post_stream)
                _feq = self.equilibrium.neon_functional(_rho, _u)
                if wp.static(hasattr(self.collision, "functional_l2")):
                    # Near-wall collision: mixing length and wall eddy viscosity (see _MIXLEN_YMAX above).
                    cs2d2 = self.compute_dtype(wp.static(self.collision.cs2_delta2_value))
                    taumin = self.compute_dtype(wp.static(self.collision.tau_min_value))
                    y_w = self.compute_dtype(1.0e3)  # wall distance in voxels; far by default
                    if _boundary_id == wp.uint8(0):
                        y_w = self.compute_dtype(wp.neon_read(_norm_dist_pn, index, 0))
                    for ci in range(wp.static(len(_car_wm_ids()))):
                        if _boundary_id == wp.uint8(wp.static(_car_wm_ids()[ci])):
                            y_w = self.compute_dtype(wp.neon_read(_norm_dist_pn, index, 0))
                            nu_w = self.compute_dtype(wp.neon_read(_nu_t_pn, index, 0))
                            taumin = wp.max(taumin, self.compute_dtype(1.0) / self.compute_dtype(omega) + self.compute_dtype(3.0) * nu_w)
                    for gi in range(wp.static(len(_gnd_wm_ids()))):
                        if _boundary_id == wp.uint8(wp.static(_gnd_wm_ids()[gi])):
                            y_w = self.compute_dtype(0.5)  # floor voxel centre to the floor, voxels
                            nu_g = self.compute_dtype(wp.neon_read(_nu_t_pn, index, 0))
                            taumin = wp.max(taumin, self.compute_dtype(1.0) / self.compute_dtype(omega) + self.compute_dtype(3.0) * nu_g)
                    if y_w < self.compute_dtype(_MIXLEN_YCUT):
                        l_w = self.compute_dtype(0.41) * wp.min(y_w, self.compute_dtype(_MIXLEN_YMAX))
                        cs2d2 = wp.max(cs2d2, l_w * l_w)
                    _f_post_collision = self.collision.functional_l2(_f_post_stream, _feq, _rho, _u, omega, cs2d2, taumin)
                elif wp.static(self._collision_requires_macro):
                    _f_post_collision = self.collision.neon_functional(
                        _f_post_stream, _feq, _rho, _u, omega
                    )
                else:
                    _f_post_collision = self.collision.neon_functional(
                        _f_post_stream, _feq, omega
                    )

                if wp.static(do_bc):
                    if wp.static(f0_is_pre_stream_source):
                        _f_post_collision = apply_bc_post_collision_fused(
                            index, timestep, _boundary_id, _missing_mask, f_0_pn, f_1_pn, extrap_aux_pn, _f_post_stream, _f_post_collision,
                            _rho0_pn, _u0_pn, _relax_pn, _nu_t_pn, _norm_vec_pn, _norm_dist_pn
                        )
                    else:
                        _f_post_collision = apply_bc_post_collision_split(
                            index, timestep, _boundary_id, _missing_mask, f_0_pn, f_1_pn, extrap_aux_pn, _f_post_stream, _f_post_collision,
                            _rho0_pn, _u0_pn, _relax_pn, _nu_t_pn, _norm_vec_pn, _norm_dist_pn
                        )
                    neon_apply_aux_recovery_bc(index, _boundary_id, _missing_mask, f_0_pn, f_1_pn)

                if wp.static(do_accumulation):
                    for l in range(self.velocity_set.q):
                        push_direction = wp.neon_ngh_idx(wp.int8(_c[0, l]), wp.int8(_c[1, l]), wp.int8(_c[2, l]))
                        if level < num_levels - 1:
                            if wp.static(_restriction_is_fp32):
                                wp.neon_mres_lbm_store_fixed_f32(
                                    restriction_accumulator_pn,
                                    index,
                                    l,
                                    push_direction,
                                    wp.float32(_f_post_collision[l]),
                                )
                            else:
                                wp.neon_mres_lbm_store_fixed_f64(
                                    restriction_accumulator_pn,
                                    index,
                                    l,
                                    push_direction,
                                    wp.float64(_f_post_collision[l]),
                                )
                        wp.neon_write(f_1_pn, index, l, self.store_dtype(_f_post_collision[l]))
                else:
                    for l in range(self.velocity_set.q):
                        wp.neon_write(f_1_pn, index, l, self.store_dtype(_f_post_collision[l]))
                
                # Update rho / u fields for wall model                
                wp.neon_write(_rho1_pn, index, 0, self.store_dtype(_rho))
                for d in range(self.velocity_set.d):
                    wp.neon_write(_u1_pn, index, d, self.store_dtype(_u[d]))
             

                return _f_post_collision

            return collide_pipeline_impl

        # Compile-time specialized collision pipeline variants.
        # Split collide/stream paths have already-streamed f_0; fused finest paths
        # use f_0 as the pre-stream source field.
        collide_bc_accum = make_collide_pipeline(
            do_bc=True, do_accumulation=True, f0_is_pre_stream_source=False
        )
        collide_bc_no_accum = make_collide_pipeline(
            do_bc=True, do_accumulation=False, f0_is_pre_stream_source=False
        )
        collide_bc_accum_fused = make_collide_pipeline(
            do_bc=True, do_accumulation=True, f0_is_pre_stream_source=True
        )
        collide_bc_only_fused = make_collide_pipeline(
            do_bc=True, do_accumulation=False, f0_is_pre_stream_source=True
        )
        collide_simple = make_collide_pipeline(do_bc=False, do_accumulation=False)
        collide_accum_only = make_collide_pipeline(do_bc=False, do_accumulation=True)

        @wp.func
        def neon_stream_explode_coalesce(
            index: Any,
            f_0_pn: Any,
            coalescence_factor_pn: Any,
            restriction_accumulator_pn: Any,
        ):
            _f_post_stream = self.stream.neon_functional(f_0_pn, index)

            # NOTE: the rest direction (index 0) is skipped by starting at 1 rather
            # than by `continue`. A `continue` stops Warp unrolling this loop, which
            # makes the vec_t<27> writes below runtime-indexed and forces the vector
            # into local memory. Same arithmetic, same order.
            for l in range(1, self.velocity_set.q):

                pull_direction = wp.neon_ngh_idx(wp.int8(-_c[0, l]), wp.int8(-_c[1, l]), wp.int8(-_c[2, l]))

                # Use the physical population field only for topology and normal
                # streaming/explosion.  No integer payload is ever stored in f_0/f_1.
                has_ngh_at_same_level = wp.bool(False)
                wp.neon_read_ngh(
                    f_0_pn,
                    index,
                    pull_direction,
                    l,
                    self.store_dtype(0),
                    has_ngh_at_same_level,
                )

                if not wp.neon_has_finer_ngh(f_0_pn, index, pull_direction):
                    # No finer ngh in the pull direction (opposite of l)
                    if not has_ngh_at_same_level:
                        # No same-level ngh — could we have a coarser-level ngh?
                        if wp.neon_has_parent(f_0_pn, index):
                            # Halo cell on top of us (parent exists)
                            has_a_coarser_ngh = wp.bool(False)
                            exploded_pop = wp.neon_lbm_read_coarser_ngh(f_0_pn, index, pull_direction, l, self.store_dtype(0), has_a_coarser_ngh)
                            if has_a_coarser_ngh:
                                # No finer ngh in pull direction, no same-level ngh,
                                # but a parent (ghost cell) exists with a coarser ngh
                                # -> Explosion: read the exploded population from the
                                #    coarser level's halo.
                                _f_post_stream[l] = self.compute_dtype(exploded_pop)
                else:
                    # Finer ngh exists in the pull direction (opposite of l).
                    if has_ngh_at_same_level:
                        # -> Coalescence: read the fixed-point integer sum from the
                        # dedicated accumulator field, decode, clamp as before,
                        # and apply the raw-last 1/N factor.
                        has_accumulator_value = wp.bool(False)
                        fixed_sum = wp.neon_read_ngh(
                            restriction_accumulator_pn,
                            index,
                            pull_direction,
                            l,
                            _restriction_accumulator_zero,
                            has_accumulator_value,
                        )
                        accumulated = self.compute_dtype(0.0)
                        if has_accumulator_value:
                            if wp.static(_restriction_is_fp32):
                                accumulated = self.compute_dtype(
                                    wp.neon_mres_lbm_decode_fixed_f32(fixed_sum)
                                )
                            else:
                                accumulated = self.compute_dtype(
                                    wp.neon_mres_lbm_decode_fixed_f64(fixed_sum)
                                )
                        # Preserve the raw-last baseline's downstream arithmetic:
                        # clamp and apply 1/N in compute precision.  The only
                        # intended change is eliminating per-deposit quantization.
                        accumulated = wp.max(
                            accumulated, self.compute_dtype(0.0)
                        )
                        coalescence_factor = self.compute_dtype(
                            wp.neon_read(coalescence_factor_pn, index, l)
                        )
                        _f_post_stream[l] = self.compute_dtype(
                            accumulated * coalescence_factor
                        )

            return _f_post_stream

        @neon.Container.factory(name="initialize_extrap_aux")
        def initialize_extrap_aux(
            level: int,
            f_0_fd: Any,
            bc_mask_fd: Any,
            missing_mask_fd: Any,
            extrap_aux_fd: Any,
        ):
            """Initialize dedicated ExtrapolationOutflowBC storage.

            This is a one-time setup path.  The simulation manager launches it
            only on refinement levels that actually contain ExtrapolationOutflowBC
            indices.  Runtime collision subsequently refreshes the values before
            every split-level stream.
            """

            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                missing_mask_pn = loader.get_mres_read_handle(missing_mask_fd)
                extrap_aux_pn = loader.get_mres_write_handle(extrap_aux_fd)

                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)

                    for i in range(wp.static(len(self.boundary_conditions))):
                        if wp.static(self.boundary_conditions[i].id in extrapolation_outflow_bc_ids):
                            if _boundary_id == wp.static(self.boundary_conditions[i].id):
                                _f0_thread, _missing_mask = neon_get_thread_data(
                                    f_0_pn, missing_mask_pn, index
                                )
                                wp.static(self.boundary_conditions[i].assemble_auxiliary_data_multires)(
                                    index,
                                    0,
                                    _missing_mask,
                                    f_0_pn,
                                    f_0_pn,
                                    _f0_thread,
                                    _f0_thread,
                                    extrap_aux_pn,
                                    wp.int32(0),
                                )

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="collide_coarse")
        def collide_coarse(level: int, f_0_fd: Any, f_1_fd: Any, bc_mask_fd: Any, missing_mask_fd: Any, extrap_aux_fd: Any, restriction_accumulator_fd: Any, omega: Any, timestep: int, accumulate_to_coarser: bool, _rho0: Any, _u0: Any,  _rho1: Any,  _u1: Any,  _relax: Any, _nu_t: Any, normal_vector: Any,normal_distance: Any):
            num_levels = f_0_fd.get_grid().num_levels
            collision_pipeline = (
                collide_bc_accum if accumulate_to_coarser else collide_bc_no_accum
            )

            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                if level + 1 < f_0_fd.get_grid().num_levels:
                    f_0_pn = loader.get_mres_write_handle(f_0_fd, neon.Loader.Operation.stencil_up)
                    f_1_pn = loader.get_mres_write_handle(f_1_fd, neon.Loader.Operation.stencil_up)
                else:
                    f_0_pn = loader.get_mres_read_handle(f_0_fd)
                    f_1_pn = loader.get_mres_write_handle(f_1_fd)
                # Every parent collision clears its local child-halo accumulator
                # cells.  When this level also restricts upward, request stencil_up
                # so the same handle can atomically deposit into its own parent.
                if accumulate_to_coarser and level + 1 < num_levels:
                    restriction_accumulator_pn = loader.get_mres_write_handle(
                        restriction_accumulator_fd, neon.Loader.Operation.stencil_up
                    )
                else:
                    restriction_accumulator_pn = loader.get_mres_write_handle(
                        restriction_accumulator_fd
                    )
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                missing_mask_pn = loader.get_mres_read_handle(missing_mask_fd)
                if has_extrapolation_outflow:
                    extrap_aux_pn = loader.get_mres_write_handle(extrap_aux_fd)
                else:
                    extrap_aux_pn = f_1_pn
                _rho0_pn = loader.get_mres_read_handle(_rho0)
                _u0_pn = loader.get_mres_read_handle(_u0)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)
                _relax_pn = loader.get_mres_write_handle(_relax)
                _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                _norm_dist_pn = loader.get_mres_write_handle(normal_distance)


                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    has_child = wp.neon_has_child(f_0_pn, index)

                    # This coarse halo will receive raw-last deposits from the
                    # finer level later in the skeleton.  Clear the dedicated
                    # int64 field locally now: one thread owns each cell/cardinality,
                    # so no atomic reset or extra container is required.
                    if has_child:
                        for l in range(1, self.velocity_set.q):
                            wp.neon_write(
                                restriction_accumulator_pn,
                                index,
                                l,
                                _restriction_accumulator_zero,
                            )

                    if _boundary_id == wp.uint8(BC_SOLID):
                        return
                    if not has_child:
                        _f0_thread, _missing_mask = neon_get_thread_data(f_0_pn, missing_mask_pn, index)
                        collision_pipeline(
                            index,
                            timestep,
                            _boundary_id,
                            _missing_mask,
                            f_0_pn,
                            f_1_pn,
                            extrap_aux_pn,
                            _f0_thread,
                            omega,
                            num_levels,
                            level,
                            restriction_accumulator_pn,
                            _rho0_pn,
                            _u0_pn,
                            _rho1_pn,
                            _u1_pn,
                            _relax_pn, _nu_t_pn,
                            _norm_vec_pn,
                            _norm_dist_pn,
                        )
                    else:
                        for l in range(self.velocity_set.q):
                            wp.neon_write(f_1_pn, index, l, self.store_dtype(0))

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="SFV_collide_coarse")
        def SFV_collide_coarse(level: int, f_0_fd: Any, f_1_fd: Any, bc_mask_fd: Any, missing_mask_fd: Any, omega: Any, timestep: int, _rho0: Any, _u0: Any,  _rho1: Any,  _u1: Any,  _relax: Any, _nu_t: Any, normal_vector: Any,normal_distance: Any):
            """Collision on SFV voxels only — no BCs, no multi-resolution accumulation."""

            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                f_1_pn = loader.get_mres_write_handle(f_1_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                _rho0_pn = loader.get_mres_read_handle(_rho0)
                _u0_pn = loader.get_mres_read_handle(_u0)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)
                _relax_pn = loader.get_mres_write_handle(_relax)
                _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                _norm_dist_pn = loader.get_mres_write_handle(normal_distance)

                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id != wp.uint8(BC_SFV):
                        return
                    # SFV collision needs local populations, but do_bc=False means
                    # missing_mask is compile-time dead. Avoid the q-byte mask read.
                    _f0_thread = neon_get_f0(f_0_pn, index)
                    _no_missing_mask = _missing_mask_vec()
                    collide_simple(
                        index,
                        0,
                        _boundary_id,
                        _no_missing_mask,
                        f_0_pn,
                        f_1_pn,
                        f_1_pn,  # dummy aux handle; do_bc=False is compile-time dead
                        _f0_thread,
                        omega,
                        0,
                        level,
                        f_1_pn,
                        _rho0_pn,
                        _u0_pn,
                        _rho1_pn,
                        _u1_pn,
                        _relax_pn, _nu_t_pn,
                        _norm_vec_pn,
                        _norm_dist_pn,
                    )

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="CFV_collide_coarse")
        def CFV_collide_coarse(level: int, f_0_fd: Any, f_1_fd: Any, bc_mask_fd: Any, missing_mask_fd: Any, extrap_aux_fd: Any, restriction_accumulator_fd: Any, omega: Any, timestep: int, accumulate_to_coarser: bool, _rho0: Any, _u0: Any,  _rho1: Any,  _u1: Any,  _relax: Any, _nu_t: Any, normal_vector: Any,normal_distance: Any):
            """Collision on CFV voxels only — skips both solid and SFV."""
            num_levels = f_0_fd.get_grid().num_levels
            collision_pipeline = (
                collide_bc_accum if accumulate_to_coarser else collide_bc_no_accum
            )

            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                if level + 1 < f_0_fd.get_grid().num_levels:
                    f_0_pn = loader.get_mres_write_handle(f_0_fd, neon.Loader.Operation.stencil_up)
                    f_1_pn = loader.get_mres_write_handle(f_1_fd, neon.Loader.Operation.stencil_up)
                else:
                    f_0_pn = loader.get_mres_read_handle(f_0_fd)
                    f_1_pn = loader.get_mres_write_handle(f_1_fd)
                # Every parent collision clears its local child-halo accumulator
                # cells.  When this level also restricts upward, request stencil_up
                # so the same handle can atomically deposit into its own parent.
                if accumulate_to_coarser and level + 1 < num_levels:
                    restriction_accumulator_pn = loader.get_mres_write_handle(
                        restriction_accumulator_fd, neon.Loader.Operation.stencil_up
                    )
                else:
                    restriction_accumulator_pn = loader.get_mres_write_handle(
                        restriction_accumulator_fd
                    )
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                missing_mask_pn = loader.get_mres_read_handle(missing_mask_fd)
                if has_extrapolation_outflow:
                    extrap_aux_pn = loader.get_mres_write_handle(extrap_aux_fd)
                else:
                    extrap_aux_pn = f_1_pn
                _rho0_pn = loader.get_mres_read_handle(_rho0)
                _u0_pn = loader.get_mres_read_handle(_u0)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)
                _relax_pn = loader.get_mres_write_handle(_relax)
                _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                _norm_dist_pn = loader.get_mres_write_handle(normal_distance)

                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    has_child = wp.neon_has_child(f_0_pn, index)

                    # CFV_collide_coarse is the first coarse collision container
                    # in the SFV_ALL schedule.  Reset every child-halo target before
                    # filtering solid/SFV cells so no halo can retain a prior sum.
                    if has_child:
                        for l in range(1, self.velocity_set.q):
                            wp.neon_write(
                                restriction_accumulator_pn,
                                index,
                                l,
                                _restriction_accumulator_zero,
                            )

                    if _boundary_id == wp.uint8(BC_SOLID):
                        return
                    if _boundary_id == wp.uint8(BC_SFV):
                        return
                    if not has_child:
                        _f0_thread, _missing_mask = neon_get_thread_data(f_0_pn, missing_mask_pn, index)
                        collision_pipeline(
                            index,
                            timestep,
                            _boundary_id,
                            _missing_mask,
                            f_0_pn,
                            f_1_pn,
                            extrap_aux_pn,
                            _f0_thread,
                            omega,
                            num_levels,
                            level,
                            restriction_accumulator_pn,
                            _rho0_pn,
                            _u0_pn,
                            _rho1_pn,
                            _u1_pn,
                            _relax_pn, _nu_t_pn,
                            _norm_vec_pn,
                            _norm_dist_pn,
                        )
                    else:
                        for l in range(self.velocity_set.q):
                            wp.neon_write(f_1_pn, index, l, self.store_dtype(0))

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="stream_coarse_step_ABC")
        def stream_coarse_step_ABC(
            level: int,
            f_0_fd: Any,
            f_1_fd: Any,
            bc_mask_fd: Any,
            missing_mask_fd: Any,
            extrap_aux_fd: Any,
            coalescence_factor: Any,
            restriction_accumulator_fd: Any,
            timestep: int,
            _rho0: Any,
            _u0: Any,
            _rho1: Any,
            _u1: Any,
            _relax: Any,
            _nu_t: Any,
            normal_vector: Any,
            normal_distance: Any,
        ):
            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                f_1_pn = loader.get_mres_write_handle(f_1_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                missing_mask_pn = loader.get_mres_read_handle(missing_mask_fd)
                if has_extrapolation_outflow:
                    extrap_aux_pn = loader.get_mres_read_handle(extrap_aux_fd)
                else:
                    extrap_aux_pn = f_0_pn
                _rho0_pn = loader.get_mres_read_handle(_rho0)
                _u0_pn = loader.get_mres_read_handle(_u0)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)
                _relax_pn = loader.get_mres_write_handle(_relax)
                _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                _norm_dist_pn = loader.get_mres_write_handle(normal_distance)
                coalescence_factor_pn = loader.get_mres_read_handle(coalescence_factor)
                restriction_accumulator_pn = loader.get_mres_read_handle(
                    restriction_accumulator_fd
                )

                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id == wp.uint8(BC_SOLID):
                        return
                    if wp.neon_has_child(f_0_pn, index):
                        return

                    _f0_thread, _missing_mask = neon_get_thread_data(f_0_pn, missing_mask_pn, index)
                    _f_post_collision = _f0_thread
                    _f_post_stream = neon_stream_explode_coalesce(
                        index, f_0_pn, coalescence_factor_pn,
                        restriction_accumulator_pn,
                    )

                    _f_post_stream = apply_bc_post_streaming(
                        index, timestep, _boundary_id, _missing_mask, f_0_pn, f_1_pn, extrap_aux_pn, _f_post_collision, _f_post_stream,
                        _rho0_pn, _u0_pn, _relax_pn, _nu_t_pn,   _norm_vec_pn, _norm_dist_pn,
                    )
                    neon_apply_aux_recovery_bc(index, _boundary_id, _missing_mask, f_0_pn, f_1_pn)

                    for l in range(self.velocity_set.q):
                        wp.neon_write(f_1_pn, index, l, self.store_dtype(_f_post_stream[l]))
                    # Update rho / u fields for wall model
                    _rho, _u = self.macroscopic.neon_functional(_f_post_stream)
                    wp.neon_write(_rho1_pn, index, 0, self.store_dtype(_rho))
                    for d in range(self.velocity_set.d):
                        wp.neon_write(_u1_pn, index, d, self.store_dtype(_u[d]))

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="SFV_stream_coarse_step_ABC")
        def SFV_stream_coarse_step_ABC(
            level: int,
            f_0_fd: Any,
            f_1_fd: Any,
            bc_mask_fd: Any,
            missing_mask_fd: Any,
            extrap_aux_fd: Any,
            coalescence_factor: Any,
            restriction_accumulator_fd: Any,
            timestep: int,
            _rho0: Any,
            _u0: Any,
            _rho1: Any,
            _u1: Any,
            _relax: Any,
            _nu_t: Any,
            normal_vector: Any,
            normal_distance: Any,
        ):
            """Stream on CFV voxels only — skips SFV and solid."""

            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                f_1_pn = loader.get_mres_write_handle(f_1_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                missing_mask_pn = loader.get_mres_read_handle(missing_mask_fd)
                if has_extrapolation_outflow:
                    extrap_aux_pn = loader.get_mres_read_handle(extrap_aux_fd)
                else:
                    extrap_aux_pn = f_0_pn
                _rho0_pn = loader.get_mres_read_handle(_rho0)
                _u0_pn = loader.get_mres_read_handle(_u0)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)
                _relax_pn = loader.get_mres_write_handle(_relax)
                _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                _norm_dist_pn = loader.get_mres_write_handle(normal_distance)
                coalescence_factor_pn = loader.get_mres_read_handle(coalescence_factor)
                restriction_accumulator_pn = loader.get_mres_read_handle(
                    restriction_accumulator_fd
                )

                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id == wp.uint8(BC_SFV):
                        return
                    if _boundary_id == wp.uint8(BC_SOLID):
                        return
                    if wp.neon_has_child(f_0_pn, index):
                        return

                    _f0_thread, _missing_mask = neon_get_thread_data(f_0_pn, missing_mask_pn, index)
                    _f_post_collision = _f0_thread
                    _f_post_stream = neon_stream_explode_coalesce(
                        index, f_0_pn, coalescence_factor_pn,
                        restriction_accumulator_pn,
                    )

                    _f_post_stream = apply_bc_post_streaming(
                        index, timestep, _boundary_id, _missing_mask, f_0_pn, f_1_pn, extrap_aux_pn, _f_post_collision, _f_post_stream,
                        _rho0_pn, _u0_pn, _relax_pn, _nu_t_pn,   _norm_vec_pn, _norm_dist_pn,
                    )
                    neon_apply_aux_recovery_bc(index, _boundary_id, _missing_mask, f_0_pn, f_1_pn)

                    for l in range(self.velocity_set.q):
                        wp.neon_write(f_1_pn, index, l, self.store_dtype(_f_post_stream[l]))

                    # Update rho / u fields for wall model
                    _rho, _u = self.macroscopic.neon_functional(_f_post_stream)
                    wp.neon_write(_rho1_pn, index, 0, self.store_dtype(_rho))
                    for d in range(self.velocity_set.d):
                        wp.neon_write(_u1_pn, index, d, self.store_dtype(_u[d]))

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="SFV_reset_bc_mask")
        def SFV_reset_bc_mask(
            level: int,
            f_0_fd: Any,
            f_1_fd: Any,
            bc_mask_fd: Any,
            missing_mask_fd: Any,
            _rho0: Any,
            _u0: Any,
            _rho1: Any,
            _u1: Any,
            _relax: Any,
            _nu_t: Any,
            normal_vector: Any,
            normal_distance: Any,
        ):
            """
            Setting the BC type to BC_SFV
            """

            def ll_stream_coarse(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)

                f_0_pn = loader.get_mres_read_handle(f_0_fd)

                bc_mask_pn = loader.get_mres_write_handle(bc_mask_fd)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)

                _c = self.velocity_set.c

                @wp.func
                def cl_stream_coarse(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id == wp.uint8(BC_SOLID):
                        return
                    if _boundary_id != 0:
                        return

                    if wp.neon_has_child(f_0_pn, index):
                        # we are a halo cell so we just exit
                        return

                    # Classification itself needs topology only. Defer the
                    # D3Q27 stream until the voxel is proven to be SFV.
                    # NOTE: the rest direction (index 0) is skipped by starting at 1 rather
                    # than by `continue`. A `continue` stops Warp unrolling this loop, which
                    # makes the vec_t<27> writes below runtime-indexed and forces the vector
                    # into local memory. Same arithmetic, same order.
                    for l in range(1, self.velocity_set.q):

                        pull_direction = wp.neon_ngh_idx(wp.int8(-_c[0, l]), wp.int8(-_c[1, l]), wp.int8(-_c[2, l]))

                        has_ngh_at_same_level = wp.bool(False)
                        wp.neon_read_ngh(f_0_pn, index, pull_direction, l, self.store_dtype(0), has_ngh_at_same_level)

                        if not wp.neon_has_finer_ngh(f_0_pn, index, pull_direction):
                            if not has_ngh_at_same_level:
                                if wp.neon_has_parent(f_0_pn, index):
                                    has_a_coarser_ngh = wp.bool(False)
                                    wp.neon_lbm_read_coarser_ngh(f_0_pn, index, pull_direction, l, self.store_dtype(0), has_a_coarser_ngh)
                                    if has_a_coarser_ngh:
                                        # Explosion: not an SFV
                                        return
                        else:
                            if has_ngh_at_same_level:
                                # Coalescence: not an SFV
                                return

                    # Voxel is a pure fluid cell with no multi-resolution interactions.
                    wp.neon_write(bc_mask_pn, index, 0, wp.uint8(BC_SFV))

                    # Only confirmed SFV cells need this setup-time rho/u update.
                    _f_post_stream = self.stream.neon_functional(f_0_pn, index)
                    _rho, _u = self.macroscopic.neon_functional(_f_post_stream)
                    wp.neon_write(_rho1_pn, index, 0, self.store_dtype(_rho))
                    for d in range(self.velocity_set.d):
                        wp.neon_write(_u1_pn, index, d, self.store_dtype(_u[d]))
                    
                    

                loader.declare_kernel(cl_stream_coarse)

            return ll_stream_coarse

        @neon.Container.factory(name="SFV_stream_coarse_step")
        def SFV_stream_coarse_step(level: int, f_0_fd: Any, f_1_fd: Any, bc_mask_fd: Any, missing_mask_fd: Any, _rho0: Any, _u0: Any,  _rho1: Any,  _u1: Any,  _relax: Any, _nu_t: Any, normal_vector: Any,normal_distance: Any):
            def ll_stream_coarse(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)

                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                f_1_pn = loader.get_mres_write_handle(f_1_fd)

                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)

                _c = self.velocity_set.c

                @wp.func
                def cl_stream_coarse(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id != wp.uint8(BC_SFV):
                        return
                    # BC_SFV voxel type:
                    #   - They are not BC voxels
                    #   - They are not on a resolution jump -> they do not do coalescence or explosion
                    #   - They are not mr halo cells

                    # Pure SFV stream path: local pre-stream populations and
                    # missing_mask are not consumed downstream.
                    _f_post_stream = self.stream.neon_functional(f_0_pn, index)

                    for l in range(self.velocity_set.q):
                        wp.neon_write(f_1_pn, index, l, self.store_dtype(_f_post_stream[l]))
                    
                    # Update rho / u fields for wall model
                    _rho, _u = self.macroscopic.neon_functional(_f_post_stream)
                    wp.neon_write(_rho1_pn, index, 0, self.store_dtype(_rho))
                    for d in range(self.velocity_set.d):
                        wp.neon_write(_u1_pn, index, d, self.store_dtype(_u[d]))

                loader.declare_kernel(cl_stream_coarse)

            return ll_stream_coarse

        @wp.func
        def neon_stream_finest_with_explosion(
            index: Any,
            f_0_pn: Any,
            explosion_src_pn: Any,
        ):
            _f_post_stream = self.stream.neon_functional(f_0_pn, index)

            # NOTE: the rest direction (index 0) is skipped by starting at 1 rather
            # than by `continue`. A `continue` stops Warp unrolling this loop, which
            # makes the vec_t<27> writes below runtime-indexed and forces the vector
            # into local memory. Same arithmetic, same order.
            for l in range(1, self.velocity_set.q):

                pull_direction = wp.neon_ngh_idx(wp.int8(-_c[0, l]), wp.int8(-_c[1, l]), wp.int8(-_c[2, l]))

                has_ngh_at_same_level = wp.bool(False)
                wp.neon_read_ngh(f_0_pn, index, pull_direction, l, self.store_dtype(0), has_ngh_at_same_level)

                if not has_ngh_at_same_level:
                    # No same-level ngh — could we have a coarser-level ngh?
                    if wp.neon_has_parent(f_0_pn, index):
                        # Parent exists — try to read the exploded population from the coarser level
                        has_a_coarser_ngh = wp.bool(False)
                        exploded_pop = wp.neon_lbm_read_coarser_ngh(
                            explosion_src_pn, index, pull_direction, l, self.store_dtype(0), has_a_coarser_ngh
                        )
                        if has_a_coarser_ngh:
                            # No finer ngh in pull direction, no same-level ngh,
                            # but a parent (ghost cell) exists with a coarser ngh
                            # -> Explosion: read the exploded population from the
                            #    coarser level's halo.
                            _f_post_stream[l] = self.compute_dtype(exploded_pop)

            return _f_post_stream

        @neon.Container.factory(name="finest_fused_pull")
        def finest_fused_pull(
            level: int,
            f_0_fd: Any,
            f_1_fd: Any,
            bc_mask_fd: Any,
            missing_mask_fd: Any,
            extrap_aux_fd: Any,
            restriction_accumulator_fd: Any,
            omega: Any,
            timestep: Any,
            is_f1_the_explosion_src_field: bool,
            accumulate_to_coarser: bool,
            _rho0: Any,
            _u0: Any,
            _rho1: Any,
            _u1: Any,
            _relax: Any,
            _nu_t: Any,
            normal_vector: Any,
            normal_distance: Any,
        ):
            if level != 0:
                raise Exception("Only the finest level is supported for now")
            num_levels = f_0_fd.get_grid().num_levels
            collision_pipeline = (
                collide_bc_accum_fused
                if accumulate_to_coarser
                else collide_bc_only_fused
            )

            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                if level + 1 < f_0_fd.get_grid().num_levels:
                    f_0_pn = loader.get_mres_write_handle(f_0_fd, neon.Loader.Operation.stencil_up)
                    f_1_pn = loader.get_mres_write_handle(f_1_fd, neon.Loader.Operation.stencil_up)
                else:
                    f_0_pn = loader.get_mres_read_handle(f_0_fd)
                    f_1_pn = loader.get_mres_write_handle(f_1_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                missing_mask_pn = loader.get_mres_read_handle(missing_mask_fd)
                if has_extrapolation_outflow:
                    extrap_aux_pn = loader.get_mres_write_handle(extrap_aux_fd)
                else:
                    extrap_aux_pn = f_1_pn
                _rho0_pn = loader.get_mres_read_handle(_rho0)
                _u0_pn = loader.get_mres_read_handle(_u0)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)
                _relax_pn = loader.get_mres_write_handle(_relax)
                _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                _norm_dist_pn = loader.get_mres_write_handle(normal_distance)
                explosion_src_pn = f_1_pn if is_f1_the_explosion_src_field else f_0_pn
                if accumulate_to_coarser:
                    restriction_accumulator_pn = loader.get_mres_write_handle(
                        restriction_accumulator_fd, neon.Loader.Operation.stencil_up
                    )
                else:
                    restriction_accumulator_pn = loader.get_mres_read_handle(
                        restriction_accumulator_fd
                    )

                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id == wp.uint8(BC_SOLID):
                        return
                    if wp.neon_has_child(f_0_pn, index):
                        return

                    _f0_thread, _missing_mask = neon_get_thread_data(f_0_pn, missing_mask_pn, index)
                    _f_post_collision = _f0_thread
                    _f_post_stream = neon_stream_finest_with_explosion(index, f_0_pn, explosion_src_pn)

                    _f_post_stream = apply_bc_post_streaming(
                        index, timestep, _boundary_id, _missing_mask, f_0_pn, f_1_pn, extrap_aux_pn, _f_post_collision, _f_post_stream,
                        _rho0_pn, _u0_pn, _relax_pn, _nu_t_pn,  _norm_vec_pn, _norm_dist_pn,
                    )

                    collision_pipeline(
                        index,
                        timestep,
                        _boundary_id,
                        _missing_mask,
                        f_0_pn,
                        f_1_pn,
                        extrap_aux_pn,
                        _f_post_stream,
                        omega,
                        num_levels,
                        level,
                        restriction_accumulator_pn,
                        _rho0_pn,
                        _u0_pn,
                        _rho1_pn,
                        _u1_pn,
                        _relax_pn, _nu_t_pn,
                        _norm_vec_pn,
                        _norm_dist_pn,
                    )

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="mark_needs_mres")
        def mark_needs_mres(level: int, f_0_fd: Any, bc_mask_fd: Any, needs_mres_fd: Any):
            """Precompute which voxels touch a multi-resolution interface.

            This is a setup-time topology classification. The grid topology is
            static during the wind-tunnel solve, so the one-byte result can be
            reused by every finest-level ping/pong step. BC voxels are included
            so BC-only, MRES-only, and BC+MRES paths can be compiled separately.
            """
            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                needs_pn = loader.get_mres_write_handle(needs_mres_fd)

                @wp.func
                def classify(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id == wp.uint8(BC_SOLID):
                        wp.neon_write(needs_pn, index, 0, wp.uint8(0))
                        return

                    _flag = wp.uint8(0)
                    # NOTE: the rest direction (index 0) is skipped by starting at 1 rather
                    # than by `continue`. A `continue` stops Warp unrolling this loop, which
                    # makes the vec_t<27> writes below runtime-indexed and forces the vector
                    # into local memory. Same arithmetic, same order.
                    for l in range(1, self.velocity_set.q):

                        pull_direction = wp.neon_ngh_idx(
                            wp.int8(-_c[0, l]),
                            wp.int8(-_c[1, l]),
                            wp.int8(-_c[2, l]),
                        )

                        has_ngh_at_same_level = wp.bool(False)
                        wp.neon_read_ngh(
                            f_0_pn,
                            index,
                            pull_direction,
                            l,
                            self.store_dtype(0),
                            has_ngh_at_same_level,
                        )

                        if not wp.neon_has_finer_ngh(f_0_pn, index, pull_direction):
                            if not has_ngh_at_same_level:
                                if wp.neon_has_parent(f_0_pn, index):
                                    has_a_coarser_ngh = wp.bool(False)
                                    wp.neon_lbm_read_coarser_ngh(
                                        f_0_pn,
                                        index,
                                        pull_direction,
                                        l,
                                        self.store_dtype(0),
                                        has_a_coarser_ngh,
                                    )
                                    if has_a_coarser_ngh:
                                        _flag = wp.uint8(1)
                        else:
                            if has_ngh_at_same_level:
                                _flag = wp.uint8(1)

                    # Halo cells are skipped by the fused kernels, but keep the
                    # classification conservative if that policy changes later.
                    if wp.neon_has_child(f_0_pn, index):
                        _flag = wp.uint8(1)

                    wp.neon_write(needs_pn, index, 0, _flag)

                loader.declare_kernel(classify)

            return ll

        @neon.Container.factory(name="mark_cfv_blocks")
        def mark_cfv_blocks(level: int, f_0_fd: Any, bc_mask_fd: Any, needs_mres_fd: Any, p0: int, p1: int, p2: int, nblk: int):
            """Flag every finest-level voxel that belongs to each CFV class.

            Mirrors the class tests of make_cfv_finest_split exactly (cls 0 = CFV_BC, 1 = CFV_MRES_NOBC,
            2 = CFV_MRES_BC). Setup-time only; the flags become per-class lists so each CFV kernel launches
            one thread per voxel it can process. Flags go to a window of nblk data blocks (see neon_mark_voxel).
            """
            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                needs_pn = loader.get_mres_read_handle(needs_mres_fd)

                @wp.func
                def device(index: Any):
                    _b = wp.neon_read(bc_mask_pn, index, 0)
                    if _b == wp.uint8(BC_SOLID):
                        return
                    if _b == wp.uint8(BC_SFV):
                        return
                    if wp.neon_has_child(f_0_pn, index):
                        return
                    _n = wp.neon_read(needs_pn, index, 0)
                    if _n == wp.uint8(0):
                        if _b != wp.uint8(BC_NONE):
                            wp.neon_mark_voxel(index, p0, p1, p2, 0, nblk)
                    else:
                        if _b == wp.uint8(BC_NONE):
                            wp.neon_mark_voxel(index, p0, p1, p2, 1, nblk)
                        else:
                            wp.neon_mark_voxel(index, p0, p1, p2, 2, nblk)

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="mark_coarse_cfv")
        def mark_coarse_cfv(level: int, f_0_fd: Any, bc_mask_fd: Any, p0: int, p1: int, p2: int, nblk: int):
            """Flag the voxels of one coarse level that the CFV coarse kernels process.

            cls 0 = voxels CFV_collide_coarse acts on (a voxel with children, which clears its accumulator, or a
            non-solid non-SFV voxel); cls 1 = voxels SFV_stream_coarse_step_ABC acts on (non-solid, non-SFV, no
            children). Same tests as those kernels. Setup-time only.
            """
            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)

                @wp.func
                def device(index: Any):
                    _b = wp.neon_read(bc_mask_pn, index, 0)
                    _has_child = wp.neon_has_child(f_0_pn, index)
                    _cfv = _b != wp.uint8(BC_SOLID) and _b != wp.uint8(BC_SFV)
                    if _has_child or _cfv:
                        wp.neon_mark_voxel(index, p0, p1, p2, 0, nblk)
                    if _cfv and not _has_child:
                        wp.neon_mark_voxel(index, p0, p1, p2, 1, nblk)

                loader.declare_kernel(device)

            return ll

        @neon.Container.factory(name="CFV_finest_fused_pull")
        def CFV_finest_fused_pull(
            level: int,
            f_0_fd: Any,
            f_1_fd: Any,
            bc_mask_fd: Any,
            missing_mask_fd: Any,
            extrap_aux_fd: Any,
            restriction_accumulator_fd: Any,
            omega: Any,
            timestep: Any,
            is_f1_the_explosion_src_field: bool,
            accumulate_to_coarser: bool,
            _rho0: Any,
            _u0: Any,
            _rho1: Any,
            _u1: Any,
            _relax: Any,
            _nu_t: Any,
            normal_vector: Any,
            normal_distance: Any,
        ):
            """Fused stream+collide on CFV voxels at the finest level — skips SFV and solid."""
            if level != 0:
                raise Exception("Only the finest level is supported for now")
            num_levels = f_0_fd.get_grid().num_levels
            collision_pipeline = (
                collide_bc_accum_fused
                if accumulate_to_coarser
                else collide_bc_only_fused
            )

            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                if level + 1 < f_0_fd.get_grid().num_levels:
                    f_0_pn = loader.get_mres_write_handle(f_0_fd, neon.Loader.Operation.stencil_up)
                    f_1_pn = loader.get_mres_write_handle(f_1_fd, neon.Loader.Operation.stencil_up)
                else:
                    f_0_pn = loader.get_mres_read_handle(f_0_fd)
                    f_1_pn = loader.get_mres_write_handle(f_1_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                missing_mask_pn = loader.get_mres_read_handle(missing_mask_fd)
                if has_extrapolation_outflow:
                    extrap_aux_pn = loader.get_mres_write_handle(extrap_aux_fd)
                else:
                    extrap_aux_pn = f_1_pn
                _rho0_pn = loader.get_mres_read_handle(_rho0)
                _u0_pn = loader.get_mres_read_handle(_u0)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)
                _relax_pn = loader.get_mres_write_handle(_relax)
                _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                _norm_dist_pn = loader.get_mres_write_handle(normal_distance)
                explosion_src_pn = f_1_pn if is_f1_the_explosion_src_field else f_0_pn
                if accumulate_to_coarser:
                    restriction_accumulator_pn = loader.get_mres_write_handle(
                        restriction_accumulator_fd, neon.Loader.Operation.stencil_up
                    )
                else:
                    restriction_accumulator_pn = loader.get_mres_read_handle(
                        restriction_accumulator_fd
                    )

                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id == wp.uint8(BC_SOLID):
                        return
                    if _boundary_id == wp.uint8(BC_SFV):
                        return
                    if wp.neon_has_child(f_0_pn, index):
                        return

                    _f0_thread, _missing_mask = neon_get_thread_data(f_0_pn, missing_mask_pn, index)
                    _f_post_collision = _f0_thread
                    _f_post_stream = neon_stream_finest_with_explosion(index, f_0_pn, explosion_src_pn)

                    _f_post_stream = apply_bc_post_streaming(
                        index, timestep, _boundary_id, _missing_mask, f_0_pn, f_1_pn, extrap_aux_pn, _f_post_collision, _f_post_stream,
                        _rho0_pn, _u0_pn, _relax_pn, _nu_t_pn,  _norm_vec_pn, _norm_dist_pn,
                    )

                    collision_pipeline(
                        index,
                        timestep,
                        _boundary_id,
                        _missing_mask,
                        f_0_pn,
                        f_1_pn,
                        extrap_aux_pn,
                        _f_post_stream,
                        omega,
                        num_levels,
                        level,
                        restriction_accumulator_pn,
                        _rho0_pn,
                        _u0_pn,
                        _rho1_pn,
                        _u1_pn,
                        _relax_pn, _nu_t_pn,
                        _norm_vec_pn,
                        _norm_dist_pn,
                    )

                loader.declare_kernel(device)

            return ll

        def make_cfv_finest_split(does_mres: bool, does_bc: bool, name: str):
            """Create a register-focused finest-level CFV specialization.

            The three generated kernels partition CFV into BC-only, MRES-only,
            and BC+MRES classes. In particular, the common MRES/no-BC kernel is
            compiled with do_bc=False, so HybridBC/wall-model functionals are
            absent from that kernel rather than hidden behind a runtime branch.
            """
            @neon.Container.factory(name=name)
            def cfv_finest_split(
                level: int,
                f_0_fd: Any,
                f_1_fd: Any,
                bc_mask_fd: Any,
                missing_mask_fd: Any,
                extrap_aux_fd: Any,
                restriction_accumulator_fd: Any,
                omega: Any,
                timestep: Any,
                is_f1_the_explosion_src_field: bool,
                accumulate_to_coarser: bool,
                _rho0: Any,
                _u0: Any,
                _rho1: Any,
                _u1: Any,
                _relax: Any,
                _nu_t: Any,
                normal_vector: Any,
                normal_distance: Any,
            ):
                if level != 0:
                    raise Exception("Only the finest level is supported for now")
                num_levels = f_0_fd.get_grid().num_levels
                if does_mres and does_bc:
                    collision_pipeline = (
                        collide_bc_accum_fused
                        if accumulate_to_coarser
                        else collide_bc_only_fused
                    )
                elif does_mres:
                    collision_pipeline = (
                        collide_accum_only
                        if accumulate_to_coarser
                        else collide_simple
                    )
                else:
                    collision_pipeline = collide_bc_only_fused

                def ll(loader: neon.Loader):
                    loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                    if level + 1 < f_0_fd.get_grid().num_levels:
                        f_0_pn = loader.get_mres_write_handle(f_0_fd, neon.Loader.Operation.stencil_up)
                        f_1_pn = loader.get_mres_write_handle(f_1_fd, neon.Loader.Operation.stencil_up)
                    else:
                        f_0_pn = loader.get_mres_read_handle(f_0_fd)
                        f_1_pn = loader.get_mres_write_handle(f_1_fd)

                    bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                    needs_mres_pn = loader.get_mres_read_handle(self.needs_mres)
                    # Keep the handle defined for both specializations. The
                    # no-BC kernel never reads from it because the wp.static
                    # BC branch is removed during code generation.
                    missing_mask_pn = loader.get_mres_read_handle(missing_mask_fd)
                    if has_extrapolation_outflow and does_bc:
                        extrap_aux_pn = loader.get_mres_write_handle(extrap_aux_fd)
                    else:
                        extrap_aux_pn = f_1_pn
                    _rho0_pn = loader.get_mres_read_handle(_rho0)
                    _u0_pn = loader.get_mres_read_handle(_u0)
                    _rho1_pn = loader.get_mres_write_handle(_rho1)
                    _u1_pn = loader.get_mres_write_handle(_u1)
                    _relax_pn = loader.get_mres_write_handle(_relax)
                    _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                    _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                    _norm_dist_pn = loader.get_mres_write_handle(normal_distance)
                    explosion_src_pn = f_1_pn if is_f1_the_explosion_src_field else f_0_pn
                    if does_mres and accumulate_to_coarser:
                        restriction_accumulator_pn = loader.get_mres_write_handle(
                            restriction_accumulator_fd, neon.Loader.Operation.stencil_up
                        )
                    else:
                        restriction_accumulator_pn = loader.get_mres_read_handle(
                            restriction_accumulator_fd
                        )

                    @wp.func
                    def device(index: Any):
                        _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                        if _boundary_id == wp.uint8(BC_SOLID):
                            return
                        if _boundary_id == wp.uint8(BC_SFV):
                            return
                        if wp.neon_has_child(f_0_pn, index):
                            return

                        _needs_mres = wp.neon_read(needs_mres_pn, index, 0)

                        if wp.static(does_mres):
                            if _needs_mres == wp.uint8(0):
                                return
                            if wp.static(does_bc):
                                if _boundary_id == wp.uint8(BC_NONE):
                                    return
                            else:
                                if _boundary_id != wp.uint8(BC_NONE):
                                    return
                        else:
                            if _needs_mres != wp.uint8(0):
                                return
                            # BC-only specialization should contain actual BC
                            # voxels only; ordinary no-MRES fluid is SFV.
                            if _boundary_id == wp.uint8(BC_NONE):
                                return

                        if wp.static(does_bc):
                            _f0_thread, _missing_mask = neon_get_thread_data(
                                f_0_pn, missing_mask_pn, index
                            )
                            _f_post_collision = _f0_thread
                        else:
                            # No BC functional consumes f_pre or missing_mask.
                            # Keep type-compatible dummies for the existing generic
                            # collision pipeline without issuing any field reads.
                            _f_post_collision = _f_vec()
                            _missing_mask = _missing_mask_vec()

                        if wp.static(does_mres):
                            _f_post_stream = neon_stream_finest_with_explosion(
                                index, f_0_pn, explosion_src_pn
                            )
                        else:
                            _f_post_stream = self.stream.neon_functional(f_0_pn, index)

                        if wp.static(does_bc):
                            _f_post_stream = apply_bc_post_streaming(
                                index,
                                timestep,
                                _boundary_id,
                                _missing_mask,
                                f_0_pn,
                                f_1_pn,
                                extrap_aux_pn,
                                _f_post_collision,
                                _f_post_stream,
                                _rho0_pn,
                                _u0_pn,
                                _relax_pn, _nu_t_pn,
                                _norm_vec_pn,
                                _norm_dist_pn,
                            )

                        collision_pipeline(
                            index, timestep, _boundary_id, _missing_mask,
                            f_0_pn, f_1_pn, extrap_aux_pn, _f_post_stream, omega,
                            num_levels, level, restriction_accumulator_pn,
                            _rho0_pn, _u0_pn, _rho1_pn, _u1_pn,
                            _relax_pn, _nu_t_pn, _norm_vec_pn, _norm_dist_pn,
                        )

                    loader.declare_kernel(device)

                return ll

            return cfv_finest_split

        CFV_BC_finest_fused_pull = make_cfv_finest_split(
            does_mres=False, does_bc=True, name="CFV_BC_finest_fused_pull"
        )
        CFV_MRES_NOBC_finest_fused_pull = make_cfv_finest_split(
            does_mres=True, does_bc=False, name="CFV_MRES_NOBC_finest_fused_pull"
        )
        CFV_MRES_BC_finest_fused_pull = make_cfv_finest_split(
            does_mres=True, does_bc=True, name="CFV_MRES_BC_finest_fused_pull"
        )

        @neon.Container.factory(name="SFV_finest_fused_pull")
        def SFV_finest_fused_pull(level: int, f_0_fd: Any, f_1_fd: Any, bc_mask_fd: Any, missing_mask_fd: Any, omega: Any, _rho0: Any, _u0: Any,  _rho1: Any,  _u1: Any,  _relax: Any, _nu_t: Any, normal_vector: Any,normal_distance: Any):
            """Fused stream+collide on SFV voxels at the finest level — no BCs, no explosion."""
            if level != 0:
                raise Exception("Only the finest level is supported for now")

            def ll(loader: neon.Loader):
                loader.set_mres_grid(bc_mask_fd.get_grid(), level)
                f_0_pn = loader.get_mres_read_handle(f_0_fd)
                f_1_pn = loader.get_mres_write_handle(f_1_fd)
                bc_mask_pn = loader.get_mres_read_handle(bc_mask_fd)
                _rho0_pn = loader.get_mres_read_handle(_rho0)
                _u0_pn = loader.get_mres_read_handle(_u0)
                _rho1_pn = loader.get_mres_write_handle(_rho1)
                _u1_pn = loader.get_mres_write_handle(_u1)
                _relax_pn = loader.get_mres_write_handle(_relax)
                _nu_t_pn = loader.get_mres_write_handle(_nu_t)
                _norm_vec_pn = loader.get_mres_write_handle(normal_vector)
                _norm_dist_pn = loader.get_mres_write_handle(normal_distance)

                @wp.func
                def device(index: Any):
                    _boundary_id = wp.neon_read(bc_mask_pn, index, 0)
                    if _boundary_id != wp.uint8(BC_SFV):
                        return
                    # SFV has no BC and no level jump. Streamed populations are
                    # the only collision input; skip local f0 and missing-mask reads.
                    _f_post_stream = self.stream.neon_functional(f_0_pn, index)
                    _no_missing_mask = _missing_mask_vec()
                    collide_simple(
                        index,
                        0,
                        _boundary_id,
                        _no_missing_mask,
                        f_0_pn,
                        f_1_pn,
                        f_1_pn,  # dummy aux handle; do_bc=False is compile-time dead
                        _f_post_stream,
                        omega,
                        0,
                        0,
                        f_1_pn,
                        _rho0_pn,
                        _u0_pn,
                        _rho1_pn,
                        _u1_pn,
                        _relax_pn, _nu_t_pn,
                        _norm_vec_pn,
                        _norm_dist_pn,
                    )

                loader.declare_kernel(device)

            return ll

        return None, {
            "initialize_extrap_aux": initialize_extrap_aux,
            "collide_coarse": collide_coarse,
            "stream_coarse_step_ABC": stream_coarse_step_ABC,
            "finest_fused_pull": finest_fused_pull,
            "CFV_finest_fused_pull": CFV_finest_fused_pull,
            "SFV_finest_fused_pull": SFV_finest_fused_pull,
            "SFV_reset_bc_mask": SFV_reset_bc_mask,
            "mark_needs_mres": mark_needs_mres,
            "mark_cfv_blocks": mark_cfv_blocks,
            "mark_coarse_cfv": mark_coarse_cfv,
            "CFV_BC_finest_fused_pull": CFV_BC_finest_fused_pull,
            "CFV_MRES_NOBC_finest_fused_pull": CFV_MRES_NOBC_finest_fused_pull,
            "CFV_MRES_BC_finest_fused_pull": CFV_MRES_BC_finest_fused_pull,
            "CFV_collide_coarse": CFV_collide_coarse,
            "SFV_collide_coarse": SFV_collide_coarse,
            "SFV_stream_coarse_step_ABC": SFV_stream_coarse_step_ABC,
            "SFV_stream_coarse_step": SFV_stream_coarse_step,
        }

    def add_to_app(self, **kwargs):
        """Append a container invocation to the Neon skeleton application list.

        Required keyword arguments are ``op_name`` (str) and ``app`` (list).
        All remaining keyword arguments are forwarded to the container
        factory for the given ``op_name``.  Argument validation is performed
        before the call, and a ``ValueError`` is raised on mismatch.
        """
        import inspect

        def validate_kwargs_forward(func, kwargs):
            """
            Check whether `func(**kwargs)` would be valid,
            and return *all* the issues instead of raising on the first one.

            Returns a dict; empty dict means "everything is OK".
            """
            sig = inspect.signature(func)
            params = sig.parameters

            errors = {}

            # --- 1. Positional-only required params (cannot be given via kwargs) ---
            pos_only_required = [name for name, p in params.items() if p.kind == inspect.Parameter.POSITIONAL_ONLY and p.default is inspect._empty]
            if pos_only_required:
                errors["positional_only_required"] = pos_only_required

            # --- 2. Unexpected kwargs (if no **kwargs in target) ---
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if not has_var_kw:
                allowed_kw = {
                    name
                    for name, p in params.items()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                }
                unexpected = sorted(set(kwargs) - allowed_kw)
                if unexpected:
                    errors["unexpected_kwargs"] = unexpected

            # --- 3. Missing required keyword-passable params ---
            missing_required = [
                name
                for name, p in params.items()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
                and p.default is inspect._empty  # no default
                and name not in kwargs  # not provided
            ]
            if missing_required:
                errors["missing_required"] = missing_required

            return errors

        container_generator = None
        try:
            op_name = kwargs.pop("op_name")
            app = kwargs.pop("app")
        except KeyError:
            raise ValueError("op_name and app must be provided as keyword arguments")

        try:
            container_generator = self.neon_container[op_name]
        except KeyError:
            raise ValueError(f"Operator {op_name} not found in neon container. Available operators: {list(self.neon_container.keys())}")

        errors = validate_kwargs_forward(container_generator, kwargs)
        if errors:
            raise ValueError(f"Cannot forward kwargs to target: {errors}")

        nvtx.push_range(f"New Container {op_name}", color="yellow")
        app.append(container_generator(**kwargs))
        nvtx.pop_range()

    @Operator.register_backend(ComputeBackend.NEON)
    def neon_launch(self, f_0, f_1, bc_mask, missing_mask, omega, timestep):
        raise NotImplementedError("Use MultiresSimulationManager.step() instead of launching this stepper directly.")
