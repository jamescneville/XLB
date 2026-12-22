"""
Wall-modeled ground-plane boundary condition for multi-resolution wind-tunnel simulations.

:class:`GroundWallModelBC` is a dedicated boundary condition for the flat floor of a wind
tunnel (the z-min face of the domain).  It treats the floor as a wall whose shear stress is
supplied by an equilibrium wall function, so that the floor can be meshed with voxels far
larger than the viscous sublayer and still carry a realistic boundary layer.  A moving belt
is supported by giving the wall a tangential velocity.

Why a dedicated class
---------------------
:class:`~xlb.operator.boundary_condition.bc_hybrid.HybridBC` already carries a wall model, but
it is built around mesh-based geometry: it reads a per-voxel wall normal and wall distance
that only the mesh maskers write, and it uses one lattice viscosity for the whole domain.  The
ground is neither a mesh nor confined to one level.  Its voxels sit on every level of the
multi-resolution grid, and its geometry is known exactly, so this class

* uses a compile-time wall normal (+z) and wall distance (half a voxel, from the halfway
  bounce-back link), so it reads no normal/distance fields and needs no extra masker, and
* scales the lattice viscosity to the level of the voxel it is applied on.  With acoustic
  scaling the physical viscosity is constant across levels, so ``nu_L = nu_0 / 2**L``, while
  all wall distances are measured in voxels of the voxel's own level.

Wall model
----------
The wall-modeled velocity is the zero-pressure-gradient equilibrium law of the wall that
``HybridBC`` uses for the vehicle body, without that class's pressure-gradient average and
gates:

1. Sample the velocity at the voxel directly above the boundary voxel (distance
   ``y_f = 1.5`` voxels from the wall), averaged with its in-plane neighbors (see below), and
   solve the Reichardt law of the wall for the friction velocity ``u_tau``.  The direction of
   that velocity relative to the wall is the direction of the wall shear.
2. Impose the law-of-the-wall tangent at the boundary voxel (``y_b = 0.5`` voxels), extrapolated
   to the wall, as the slip: ``u_tau (u+ - y+ du+/dy+)`` along that direction.  A bounce-back wall
   at tau ~ 0.5 transmits a shear proportional to the gradient between the wall and the voxel;
   imposing ``U(y_b)`` itself would give zero gradient and over-slip.  With the tangent the
   implied gradient is the log-law one.
3. Feed the slip velocity to a Tao et al. non-equilibrium bounce-back with Latt
   regularization, as a moving-wall velocity.
4. Hand the wall eddy viscosity ``nu_t = kappa u_tau y_b`` to the collision through the relax
   field (packed as ``4 * round(nu_t * 1e5)``, as HybridBC does).  The stepper raises the
   voxel's relaxation time to at least ``1/omega + 3 nu_t``, so the collision carries the stress
   the tangent slip implies.

Why the sample is filtered: a belt has a uniform wall velocity, but the modeled slip follows the
flow above it.  If the sampled velocity varies from voxel to voxel, so does the wall velocity,
and a wall velocity that alternates along the floor is a source and sink of mass in the boundary
row.  With an almost inviscid collision this feeds a density checkerboard that no mechanism
damps.  Averaging the sample over the 3 x 3 voxels of its layer with weights ``[1 2 1] x
[1 2 1] / 16`` removes a voxel-to-voxel alternation exactly.  A neighbor that does not exist on
the level counts as the centre sample.  ``smooth_sample=False`` samples the single voxel.

The model is never switched off or damped.  The floor is flat, so there is no curved-surface
sampling to guard against, and falling back to no-slip on voxels far larger than the viscous
sublayer is exactly the failure the model is there to avoid.

The law ignores the pressure gradient.  Near the car (ahead of the nose, at the diffuser exit,
in the wake) the floor does see adverse gradients, and an equilibrium law keeps the floor
boundary layer attached longer than a real, separating one would stay.

Only the multi-resolution Neon backend is supported.

References
----------
Reichardt, H. (1951). Vollstaendige Darstellung der turbulenten Geschwindigkeitsverteilung in
glatten Leitungen. ZAMM 31(7), 208-219.

Tao, S. et al. (2018). One-point second-order curved boundary condition for lattice Boltzmann
simulation of suspended particles. Computers & Mathematics with Applications 76(7), 1593-1607.

Latt, J. et al. (2008). Straight velocity boundaries in the lattice Boltzmann method.
Physical Review E 77, 056703.
"""

from typing import Any, Tuple, Union

import numpy as np
import warp as wp

from xlb import DefaultConfig
from xlb.velocity_set.velocity_set import VelocitySet
from xlb.precision_policy import PrecisionPolicy
from xlb.compute_backend import ComputeBackend
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.equilibrium import QuadraticEquilibrium
from xlb.operator.boundary_condition.boundary_condition import (
    ImplementationStep,
    BoundaryCondition,
    HelperFunctionsBC,
)

# Wall model geometry. Distances are in voxels of the voxel's own level.
_SLIP_RATIO_MAX = 2.0  # guard against an unconverged wall-function solve: the slip stays below this multiple of the sampled speed
_WALL_DISTANCE = 0.5  # boundary voxel centre to wall, in voxels (halfway bounce-back link)
_SAMPLE_DISTANCE = 1.0  # boundary voxel centre to sample voxel centre, in voxels (one voxel along +z)
_KAPPA = 0.41  # von Karman constant (wall eddy viscosity nu_t = kappa u_tau y_b)



class GroundWallModelBC(BoundaryCondition):
    """
    Wall-modeled flat ground (z-min face) for multi-resolution wind-tunnel simulations.

    Apply it to the bottom boundary voxels of every level, as returned per level by
    ``grid.boundary_indices_across_levels(level_data, box_side="bottom")``.

    Parameters
    ----------
    kinematic_viscosity : float
        Lattice kinematic viscosity at the finest level (level 0).  The BC rescales it to the
        level of each voxel.
    wall_velocity : tuple of float, optional
        Velocity of the ground in lattice units.  ``(0, 0, 0)`` (the default) is a static
        ground.  A belt is a tangential velocity such as ``(u_inlet, 0, 0)``; the wall-modeled
        slip is then computed relative to the belt.  The z component must be zero.
    smooth_sample : bool, optional
        Average the sampled velocity over the 3 x 3 voxels of its layer (default ``True``), so the
        wall velocity cannot alternate from voxel to voxel.  ``False`` samples the one voxel above.
    indices : list
        Per-level boundary voxel indices, as returned by
        ``grid.boundary_indices_across_levels``.
    velocity_set : VelocitySet, optional
    precision_policy : PrecisionPolicy, optional
    compute_backend : ComputeBackend, optional
        Only ``ComputeBackend.NEON`` is supported.

    Notes
    -----
    * The floor is assumed to lie half a voxel below the centre of the boundary voxels, on
      every level.  Cells are nested, so this is the same physical plane at all levels.
    * The wall model samples the voxel directly above each boundary voxel, so the voxels above
      the floor must exist on the same level.  The floor refinement slab of the mesher
      (``ground_voxel_height``) should therefore be at least 2 voxels thick.
    * The first sample point sits 1.5 voxels above the floor.  It should lie inside the
      log layer of the floor boundary layer, so choose the floor refinement level with that in
      mind.
    """

    def __init__(
        self,
        kinematic_viscosity: float,
        indices=None,
        wall_velocity: Union[Tuple[float, float, float], np.ndarray] = (0.0, 0.0, 0.0),
        smooth_sample: bool = True,
        velocity_set: VelocitySet = None,
        precision_policy: PrecisionPolicy = None,
        compute_backend: ComputeBackend = None,
    ):
        # IMPORTANT: Operator.__init__ builds the backend functionals during super().__init__(),
        # so every attribute they read must be set before the parent constructor is called.
        resolved_velocity_set = velocity_set or DefaultConfig.velocity_set
        resolved_backend = compute_backend or DefaultConfig.default_backend

        if resolved_backend != ComputeBackend.NEON:
            raise NotImplementedError("GroundWallModelBC is only implemented for the multi-resolution Neon backend.")
        if resolved_velocity_set.d != 3:
            raise NotImplementedError("GroundWallModelBC is only implemented for 3D velocity sets.")
        if indices is None:
            raise ValueError('GroundWallModelBC needs the ground voxel indices. Please provide them using keyword "indices".')
        if not kinematic_viscosity > 0.0:
            raise ValueError("kinematic_viscosity must be positive (finest-level lattice units).")

        wall_velocity = np.asarray(wall_velocity, dtype=np.float64).reshape(-1)
        if wall_velocity.shape != (3,):
            raise ValueError("wall_velocity must have three components.")
        if wall_velocity[2] != 0.0:
            raise ValueError("wall_velocity must be tangential to the ground: its z component must be zero.")

        self.kinematic_viscosity = float(kinematic_viscosity)
        self.wall_velocity = tuple(float(v) for v in wall_velocity)
        self.smooth_sample = bool(smooth_sample)

        # The slip velocity from the wall model is always applied as a moving-wall velocity.
        self.needs_moving_wall_treatment = True

        super().__init__(
            ImplementationStep.STREAMING,
            velocity_set,
            precision_policy,
            compute_backend,
            indices,
        )

        # The ground voxels are on the domain boundary, and the halfway link has a fixed distance, so
        # no mesh distance is stored. Padding is set to match the other indices-based BCs.
        self.needs_padding = True
        self.needs_mesh_distance = False

        print(f"Ground wall model enabled for BC type = {self.__class__.__name__}, wall velocity = {self.wall_velocity}.")

    def _construct_distance_decoder_function(self):
        """Distance decoder required by the shared bounce-back helpers (unused here, as the link weight is fixed)."""
        _opp_indices = self.velocity_set.opp_indices

        @wp.func
        def distance_decoder_function(f_1: Any, index: Any, direction: Any):
            return self.read_field(f_1, index, _opp_indices[direction])

        return distance_decoder_function

    def _construct_neon(self):
        compute_dtype = self.precision_policy.compute_precision.wp_dtype

        # Warp-backend helper operators, which the Neon functional calls (as HybridBC does).
        macroscopic = Macroscopic(self.velocity_set, self.precision_policy, ComputeBackend.WARP)
        equilibrium = QuadraticEquilibrium(self.velocity_set, self.precision_policy, ComputeBackend.WARP)
        bc_helper = HelperFunctionsBC(
            velocity_set=self.velocity_set,
            precision_policy=self.precision_policy,
            compute_backend=ComputeBackend.WARP,
            distance_decoder_function=self._construct_distance_decoder_function(),
        )
        self.macroscopic = macroscopic
        self.equilibrium = equilibrium
        self.bc_helper = bc_helper

        reichardt_profile = bc_helper.reichardt_profile
        solve_wall_function = bc_helper.solve_wall_function
        reichardt_derivative = bc_helper.reichardt_derivative
        store_dtype = self.precision_policy.store_precision.wp_dtype
        _u_vec = wp.vec(3, dtype=compute_dtype)
        _epsilon = compute_dtype(1e-6)
        # Floor for the (level-scaled) viscosity. It is not _epsilon: on coarse levels nu_0 / 2**L
        # is legitimately below 1e-6, and clamping it there would break the level scaling.
        _nu_floor = compute_dtype(1e-20)

        _zero = compute_dtype(0.0)
        _two = compute_dtype(2.0)

        nu_finest = compute_dtype(self.kinematic_viscosity)
        wall_ux = compute_dtype(self.wall_velocity[0])
        wall_uy = compute_dtype(self.wall_velocity[1])
        wall_uz = compute_dtype(self.wall_velocity[2])

        y_b = compute_dtype(_WALL_DISTANCE)
        y_f = compute_dtype(_WALL_DISTANCE + _SAMPLE_DISTANCE)
        slip_ratio_max = compute_dtype(_SLIP_RATIO_MAX)
        smooth_sample = self.smooth_sample

        @wp.func
        def read_velocity_ngh(_u: Any, index: Any, ngh: Any, fallback: Any):
            """Read the velocity at a same-level neighbor, keeping ``fallback`` for components with no neighbor."""
            # Build a fresh vector, so that writing a component can never alias the caller's fallback.
            u = _u_vec(fallback[0], fallback[1], fallback[2])
            for d in range(3):
                has_ngh = wp.bool(False)
                value = compute_dtype(wp.neon_read_ngh(_u, index, ngh, d, compute_dtype(0.0), has_ngh))
                if has_ngh:
                    u[d] = value
            return u

        @wp.func
        def read_filtered_velocity(_u: Any, index: Any, u_center: Any):
            """
            Average of the velocity over the 3 x 3 voxels of the sample layer, with weights
            ``[1 2 1] x [1 2 1] / 16``.  ``u_center`` is the velocity of the voxel directly above
            ``index``; a neighbor that does not exist on this level counts as ``u_center``.
            """
            u_sum = _u_vec(_zero, _zero, _zero)
            for i in range(3):
                for j in range(3):
                    dx = i - 1
                    dy = j - 1
                    weight = compute_dtype((2 - wp.abs(dx)) * (2 - wp.abs(dy))) / compute_dtype(16.0)
                    u_n = u_center
                    if dx != 0 or dy != 0:
                        ngh = wp.neon_ngh_idx(wp.int8(dx), wp.int8(dy), wp.int8(1))
                        u_n = read_velocity_ngh(_u, index, ngh, u_center)
                    u_sum = u_sum + weight * u_n
            return u_sum

        @wp.func
        def ground_wall_modeled_velocity(
            index: Any,
            _rho: Any,
            _u: Any,
        ):
            """
            Returns (wall velocity, nu_t) for the ground voxel at ``index``: the belt velocity plus the
            modeled tangent slip along the direction of the flow at the sample voxel, and the wall eddy
            viscosity kappa u_tau y_b.  The wall normal is +z and the wall lies ``y_b`` below the voxel
            centre, so no geometry is read from memory.
            """
            u_wall = _u_vec(wall_ux, wall_uy, wall_uz)

            # -----------------------------------------------------------------
            # LEVEL SCALING
            # -----------------------------------------------------------------
            # Level 0 is the finest. With acoustic scaling the physical viscosity is constant across
            # levels, so the lattice viscosity halves with every level, while distances stay in
            # voxels of this level.
            level_scale = wp.pow(_two, compute_dtype(wp.neon_level(_rho)))
            nu = wp.max(nu_finest / level_scale, _nu_floor)

            # -----------------------------------------------------------------
            # VELOCITY AT THE SAMPLE VOXEL F, THE VOXEL DIRECTLY ABOVE THE BOUNDARY VOXEL
            # -----------------------------------------------------------------
            # With no voxel above, the fallback is the wall velocity, i.e. zero relative velocity, so
            # the early return below applies and the wall simply moves with the belt.
            ngh_f = wp.neon_ngh_idx(wp.int8(0), wp.int8(0), wp.int8(1))
            u_F = read_velocity_ngh(_u, index, ngh_f, _u_vec(wall_ux, wall_uy, wall_uz))

            # The tangential velocity of F relative to the wall sets the speed and the direction of
            # the wall shear.
            u_F_rel = u_F - u_wall
            u_F_par = wp.sqrt(u_F_rel[0] * u_F_rel[0] + u_F_rel[1] * u_F_rel[1])
            if u_F_par < _epsilon:
                return u_wall, _zero

            # Average the sample with its in-plane neighbors so that the wall velocity cannot
            # alternate from voxel to voxel. This follows the check above, so a missing voxel above
            # still returns the wall velocity before any neighbor is read.
            if wp.static(smooth_sample):
                u_F_rel = read_filtered_velocity(_u, index, u_F) - u_wall
                u_F_par = wp.sqrt(u_F_rel[0] * u_F_rel[0] + u_F_rel[1] * u_F_rel[1])
                if u_F_par < _epsilon:
                    return u_wall, _zero

            streamwise = _u_vec(u_F_rel[0] / u_F_par, u_F_rel[1] / u_F_par, _zero)

            # -----------------------------------------------------------------
            # ZERO-PRESSURE-GRADIENT WALL FUNCTION: u_tau AND SLIP VELOCITY AT B
            # -----------------------------------------------------------------
            K = wp.max(u_F_par * y_f / nu, _epsilon)
            u_plus_F = solve_wall_function(K)
            u_tau = wp.max(u_F_par / wp.max(u_plus_F, _epsilon), _epsilon)

            # Tangent slip: the law-of-the-wall tangent at B extrapolated to the wall, u_tau (u+ - y+ du+/dy+)
            y_plus_B = y_b * u_tau / nu
            U_wm = u_tau * wp.max(reichardt_profile(y_plus_B) - y_plus_B * reichardt_derivative(y_plus_B), _zero)
            U_wm = wp.clamp(U_wm, _zero, slip_ratio_max * u_F_par)
            # Wall eddy viscosity on B (lattice units of this level, as u_tau and y_b are)
            nu_t = compute_dtype(_KAPPA) * u_tau * y_b

            return u_wall + U_wm * streamwise, nu_t

        @wp.func
        def ground_wall_model_nonequilibrium_regularized(
            index: Any,
            timestep: Any,
            _missing_mask: Any,
            f_0: Any,
            f_1: Any,
            f_pre: Any,
            f_post: Any,
            _rho: Any,
            _u: Any,
            _relax: Any,
        ):
            u_wall_effective, nu_t = ground_wall_modeled_velocity(index, _rho, _u)
            # Hand nu_t to the collision through relax (unpacked by the stepper on this BC's voxels)
            wp.neon_write(_relax, index, 0, store_dtype(compute_dtype(4.0) * wp.round(nu_t * compute_dtype(1.0e5))))

            # Tao et al. (2018) non-equilibrium bounce-back on the halfway link, with the modeled slip as the wall velocity
            f_post = bc_helper.interpolated_nonequilibrium_bounceback(
                index,
                _missing_mask,
                f_0,
                f_1,
                f_pre,
                f_post,
                u_wall_effective,
                wp.static(self.needs_moving_wall_treatment),
                wp.static(self.needs_mesh_distance),
            )

            # Compute density and velocity from all post-streaming populations, then regularize (Latt et al., 2008)
            rho, u = macroscopic.warp_functional(f_post)
            feq = equilibrium.warp_functional(rho, u)
            f_post = bc_helper.regularize_fpop(f_post, feq)

            return f_post

        return ground_wall_model_nonequilibrium_regularized, None
