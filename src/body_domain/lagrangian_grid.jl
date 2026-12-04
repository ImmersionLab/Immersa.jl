"""
Lagrangian (body) grid definitions for the immersed boundary projection method.

Defines the data structures representing the Lagrangian marker points that
discretise immersed bodies on the fluid grid:
  - `AbstractBody`            — root abstract type for all immersed-body models.
  - `AbstractStructuralBody`  — root abstract type for deformable (FSI) bodies.
  - `AbstractStructuralOperators` — root abstract type for their operator containers.
  - `BodyPoints`    — container for Lagrangian marker positions, velocities,
                      and quadrature weights; the fundamental Lagrangian grid object.
"""

# ---------------------------------------------------------------------------
# Root body abstract type
# ---------------------------------------------------------------------------

"""
    AbstractBody

An abstract type defining the interface for a body that interacts with the
fluid. A body specifies a set of points and prescribes the flow velocity
in a small region near each point.
"""
abstract type AbstractBody end

# ---------------------------------------------------------------------------
# Structural (deformable) body interface
# ---------------------------------------------------------------------------

"""
    AbstractStructuralBody <: AbstractBody

Root abstract type for **deformable** bodies whose motion is obtained by solving
a structural model coupled to the fluid (as opposed to `AbstractPrescribedBody`,
whose motion is imposed).

The generic FSI machinery — `FsiCoupler`, `initial_sol`, `B_deform_mul!` and the
`_coupling_step!` iteration — is written against this type. A concrete structural
model plugs in by subtyping it and providing methods for the interface below; the
solver never touches the model's fields directly.

Required interface (all dispatched on the concrete body type):

  - [`structural_scalar_type`](@ref)`(body)`  : scalar type `T` of the model.
  - [`prescribed_body`](@ref)`(body)`         : the prescribed sub-body (may be `NothingBody()`).
  - `structure_var_count(body)`               : number of structural DOFs.
  - `deforming_point_range(body)`             : index range of deforming points.
  - `prescribed_point_range(body)`            : index range of prescribed points.
  - `point_count(body)`                       : total number of Lagrangian points.
  - `structural_operators(backend, body)`     : build the `AbstractStructuralOperators`.
  - `init_structure_operators!`, `update_structure_operators!`
  - `update_structure!`, `update_structure_bc!`
  - `structure_to_fluid_displacement!`, `fluid_to_structure_force!`

The only implementation at present is
[`GeometricNonlinearBody`](@ref) (co-rotational beam).
"""
abstract type AbstractStructuralBody <: AbstractBody end

"""
    AbstractStructuralOperators

Root abstract type for the operator containers built by `structural_operators`
for an [`AbstractStructuralBody`](@ref) (mass/stiffness operators, projection
operators, internal-force vectors and scratch space).

The generic coupler [`FsiCoupler`](@ref) stores one of these and passes it back
to the model-specific routines; what it actually holds is entirely up to the
structural model.
"""
abstract type AbstractStructuralOperators end

"""
    structural_scalar_type(body::AbstractStructuralBody) -> Type

Return the scalar type `T` (e.g. `Float64`) in which `body` stores its structural
state. Used by the generic [`FsiCoupler`](@ref) constructor to allocate the
`StructuralState` and to type the solver tolerances, without assuming anything
about the body's fields or type parameters.
"""
function structural_scalar_type end

"""
    prescribed_body(body::AbstractStructuralBody) -> AbstractPrescribedBody

Return the prescribed-motion sub-body attached to `body` (e.g. a clamped root or a
moving base), or `NothingBody()` if there is none.

This is the single accessor the generic FSI code uses to reach the prescribed
points, so a structural model is free to store (or synthesise) that sub-body
however it likes. The returned value must be an `AbstractPrescribedBody`, since
the solver forwards it to `init_body_points!`, `update_body_points!` and
`update_reg!`, and its point count must match `prescribed_point_range(body)`.
"""
function prescribed_body end

# ---------------------------------------------------------------------------
# Lagrangian marker data structure
# ---------------------------------------------------------------------------

"""
    struct BodyPoints{N,T,V<:AbstractVector{SVector{N,T}},S<:AbstractVector{T}}
        x::V
        u::V
        ds::S
    end

An "immersed object container" that holds the Lagrangian body points and
their attributes.

# Fields
- `x`: Vector of body point positions (each an `SVector{N,T}`).
- `u`: Vector of body point velocities (each an `SVector{N,T}`).
- `ds`: Vector of quadrature weights (e.g., line segment lengths) for each point.
"""
struct BodyPoints{N,T,V<:AbstractVector{SVector{N,T}},S<:AbstractVector{T}}
    x::V
    u::V
    ds::S
end

"""
    BodyPoints{N,T}(backend, n_max)

Constructs a `BodyPoints` instance by pre-allocating memory for `n_max` points
on the specified `backend`.

# Arguments
- `backend`: The `KernelAbstractions` backend.
- `n_max::Int`: The maximum number of points to allocate for.

# Returns
- `BodyPoints`: A new `BodyPoints` object with `x`, `u`, and `ds` fields
  initialized as zero-filled arrays on the backend.
"""
function BodyPoints{N,T}(backend, n_max) where {N,T}
    x, u = ntuple(2) do _
        KernelAbstractions.zeros(backend, SVector{N,T}, n_max)
    end
    ds = KernelAbstractions.zeros(backend, T, n_max)
    BodyPoints(x, u, ds)
end

"""
    Base.view(points::BodyPoints, r)

Overloads `Base.view` to create a lightweight, non-allocating "slice"
or "window" of a `BodyPoints` object.

# Arguments
- `points::BodyPoints`: The original `BodyPoints` object.
- `r`: An index range (e.g., `201:400`).

# Returns
- `BodyPoints`: A new `BodyPoints` object whose fields (`x`, `u`, `ds`) are
  `view`s into the fields of the original object.
"""
function Base.view(points::BodyPoints, r)
    x = view(points.x, r)
    u = view(points.u, r)
    ds = view(points.ds, r)
    BodyPoints(x, u, ds)
end
