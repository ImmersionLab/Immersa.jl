"""
Composed spring-mass / Gaussian-membrane structural body.

Ties together the two halves developed separately:

  - `SpringMassBody`   — the internal lumped mass-spring chain (M, K, Fint, Khat)
  - `GaussianMembrane` — the kinematics mapping the interface displacement onto
                         Lagrangian marker motion

and supplies the geometric and coupling methods that the FSI solver needs, so
the composed body can be driven by `FsiCoupler`/`CNAB`.

This is a faithful port of the `SpringedMembrane` coupling in
`ImmersedBodies.jl`: `spring_to_fluid_offset`, `spring_to_fluid_pos` and
`fluid_to_spring_force`, with the same update ordering.
"""

# ---------------------------------------------------------------------------
# Body
# ---------------------------------------------------------------------------

"""
    SpringMassMembraneBody{T,S,C,V,B} <: AbstractStructuralBody

A compliant membrane driven by an internal mass-spring chain.

The chain's **interface degree of freedom** (see [`interface_dof`](@ref)) carries
the membrane displacement `q`; the membrane maps that single scalar onto the
motion of all Lagrangian markers. Every other structural DOF is internal and has
no direct effect on the fluid.

Structure and kinematics are kept as separate objects rather than merged into
one type: the dynamics know nothing about geometry, and the geometry knows
nothing about masses or stiffnesses.

# Fields
- `structure::SpringMassBody` : Internal mass-spring dynamics.
- `membrane::GaussianMembrane`: Membrane reference geometry and kinematics.
- `prescribed::B`             : Optional rigid sub-body of prescribed-motion points.

# Constructor
    SpringMassMembraneBody(; structure, membrane, prescribed=NothingBody())
"""
struct SpringMassMembraneBody{
    T,
    S<:AbstractVector{T},
    C,
    V<:AbstractVector{SVector{2,T}},
    B<:AbstractPrescribedBody,
} <: AbstractStructuralBody
    structure::SpringMassBody{T,S}
    membrane::GaussianMembrane{T,C,V}
    prescribed::B
end

SpringMassMembraneBody(; structure, membrane, prescribed=NothingBody()) =
    SpringMassMembraneBody(structure, membrane, prescribed)

# --- structural interface: delegated to the mass-spring chain ---------------

structural_scalar_type(body::SpringMassMembraneBody) =
    structural_scalar_type(body.structure)

structure_var_count(body::SpringMassMembraneBody) = structure_var_count(body.structure)

"""
    interface_dof(body::SpringMassMembraneBody) -> Int

Index of the degree of freedom that displaces the membrane, delegated to the
contained [`SpringMassBody`](@ref) — the last DOF of the chain.
"""
interface_dof(body::SpringMassMembraneBody) = interface_dof(body.structure)

interface_displacement(body::SpringMassMembraneBody, χ) =
    interface_displacement(body.structure, χ)

"""
    update_structure_bc!(χ, body::SpringMassMembraneBody, i, t)

No-op, delegated to the mass-spring chain: no structural DOF is prescribed.
"""
update_structure_bc!(χ, body::SpringMassMembraneBody, i, t) =
    update_structure_bc!(χ, body.structure, i, t)

# --- geometric interface ----------------------------------------------------

"""
    deforming_point_count(body::SpringMassMembraneBody) -> Int

Number of membrane markers — the points whose motion the structure determines.
"""
deforming_point_count(body::SpringMassMembraneBody) = length(body.membrane.xref)

deforming_point_range(body::SpringMassMembraneBody) = 1:deforming_point_count(body)

"""
    prescribed_body(body::SpringMassMembraneBody) -> AbstractPrescribedBody

The attached prescribed-motion sub-body (`NothingBody()` if none).
"""
prescribed_body(body::SpringMassMembraneBody) = body.prescribed

function prescribed_point_range(body::SpringMassMembraneBody)
    deforming_point_count(body) .+ (1:point_count(prescribed_body(body)))
end

function point_count(body::SpringMassMembraneBody)
    deforming_point_count(body) + point_count(prescribed_body(body))
end

# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

"""
    SpringMassMembraneOperators{O,W,S} <: AbstractStructuralOperators

Operators for a [`SpringMassMembraneBody`](@ref).

Holds the contained [`SpringMassOperators`](@ref) plus the two quantities the
membrane coupling needs:

- `weights` : the material-point Jacobian `∂X/∂q` at each marker — the
  `deform_weights` of the original implementation.
- `ds`      : the current (deformed) panel lengths, cached because
  [`fluid_to_structure_force!`](@ref) integrates over them but is not handed the
  body points. The original achieved the same thing with a closure that captured
  `panels` and read `panels.len` at call time.

`M`, `K`, `Khat`, `Khat_temp` and `Fint` are **forwarded** to the contained
structural operators, so the generic FSI solver reaches them as usual and there
is exactly one copy of each.
"""
@kwdef mutable struct SpringMassMembraneOperators{O<:SpringMassOperators,W,S} <:
                      AbstractStructuralOperators
    structure::O
    weights::W
    ds::S
end

# Delegate the structural operator fields to the contained mass-spring operators.
const _SPRING_MASS_OP_FIELDS = (:M, :K, :Khat, :Khat_temp, :Fint)

function Base.getproperty(ops::SpringMassMembraneOperators, name::Symbol)
    if name in _SPRING_MASS_OP_FIELDS
        return getproperty(getfield(ops, :structure), name)
    end
    getfield(ops, name)
end

Base.propertynames(::SpringMassMembraneOperators) =
    (:structure, :weights, :ds, _SPRING_MASS_OP_FIELDS...)

"""
    structural_operators(backend::CPU, body::SpringMassMembraneBody)

Allocate the operator container: the contained mass-spring operators plus
zeroed membrane Jacobian weights and panel lengths.
"""
function structural_operators(backend::CPU, body::SpringMassMembraneBody)
    T = structural_scalar_type(body)
    nb = deforming_point_count(body)

    SpringMassMembraneOperators(;
        structure=structural_operators(backend, body.structure),
        weights=zeros(SVector{2,T}, nb),
        ds=zeros(T, nb),
    )
end

"""
    _refresh_membrane_jacobian!(ops, body, q)

Recompute the material-point Jacobian at interface displacement `q` and store it
in `ops.weights`, returning the stored vector.
"""
function _refresh_membrane_jacobian!(ops::SpringMassMembraneOperators, body, q)
    w = getfield(ops, :weights)
    copyto!(w, deform_weights(body.membrane, q; n=deforming_point_count(body)))
    w
end

"""
    _cache_panel_lengths!(ops, body, points)

Copy the current deformed panel lengths of the membrane markers into `ops.ds`,
where [`fluid_to_structure_force!`](@ref) can reach them.
"""
function _cache_panel_lengths!(ops::SpringMassMembraneOperators, body, points::BodyPoints)
    copyto!(getfield(ops, :ds), view(points.ds, deforming_point_range(body)))
    nothing
end

"""
    init_structure_operators!(ops, body::SpringMassMembraneBody, points, state, dt)

Assemble the constant mass-spring operators and initialise the membrane
Jacobian and cached panel lengths.
"""
function init_structure_operators!(
    ops::SpringMassMembraneOperators,
    body::SpringMassMembraneBody,
    points::BodyPoints,
    state::StructuralState,
    dt,
)
    init_structure_operators!(
        getfield(ops, :structure), body.structure, points, state, dt
    )
    _refresh_membrane_jacobian!(ops, body, interface_displacement(body, state.χ))
    _cache_panel_lengths!(ops, body, points)

    nothing
end

"""
    update_structure_operators!(ops, body::SpringMassMembraneBody, points, state, dt)

Refresh the state-dependent operators: the internal force `Fint = K χ`, the
membrane Jacobian at the current interface displacement, and the cached panel
lengths.

The Jacobian is recomputed **on every call**, i.e. once per FSI coupling
iteration, from the structural state of that iteration. This matches the
original implementation, whose coupling loop called `update!(ops, ...)` both at
the top of the iteration and again after updating the structural state, each
time rebuilding `deform_weights` from the current `χ[end]`.
"""
function update_structure_operators!(
    ops::SpringMassMembraneOperators,
    body::SpringMassMembraneBody,
    points::BodyPoints,
    state::StructuralState,
    dt,
)
    update_structure_operators!(
        getfield(ops, :structure), body.structure, points, state, dt
    )
    _refresh_membrane_jacobian!(ops, body, interface_displacement(body, state.χ))
    _cache_panel_lengths!(ops, body, points)

    nothing
end

# ---------------------------------------------------------------------------
# Geometry update
# ---------------------------------------------------------------------------

"""
    update_structure!(points, state, body::SpringMassMembraneBody, ops, i, t)

Synchronise the Lagrangian markers with the current structural state.

Ordering follows the original implementation exactly: the material-point
Jacobian is refreshed first, then marker positions are reconstructed, then
panel lengths, then marker velocities using the freshly refreshed Jacobian.

- **Positions** come from [`membrane_marker_positions`](@ref) — equal spacing in
  *deformed* arclength, the port of `spring_to_fluid_pos`. They are **not**
  approximated as `xref + J(q)·q`; that mapping tracks material particles and
  gives measurably different points.
- **Velocities** come from the Jacobian, `u = J(q) q̇`, the port of
  `spring_to_fluid_offset` applied to `ζ`.

!!! note "Trailing panel length — intentional divergence from the legacy code"
    Panel lengths are forward differences of the current marker positions, and
    the trailing one repeats its neighbour: `ds[end] = ds[end-1]`. The legacy
    `recalculate_lengths!` instead refreshes only `len[1:n-1]` and leaves
    `len[n]` at its initial value — the last segment length of the *undeformed*
    reference curve.

    Immersa keeps the current deformed length there on purpose: `points.ds`
    also feeds `f_to_f_tilde!` and the force-redistribution weights, which need
    current geometry, so a stale reference length would be inconsistent with
    the rest of the solver. The difference is confined to the final entry and
    grows with deflection — about 0.65% of `ds[end]` at `q = 0.05` and 8.8% at
    `q = 0.2` for a unit segment — which feeds through to
    [`fluid_to_structure_force!`](@ref). The tests quantify it explicitly
    rather than absorbing it into a tolerance.
"""
function update_structure!(
    points::BodyPoints,
    state::StructuralState,
    body::SpringMassMembraneBody,
    ops::SpringMassMembraneOperators,
    i,
    t,
)
    nb = deforming_point_count(body)
    ib = view(points, deforming_point_range(body))

    q = interface_displacement(body, state.χ)
    qdot = interface_displacement(body, state.ζ)

    # The original recomputed `deform_weights` immediately before using them to
    # set the marker velocities, so refresh here rather than relying on the
    # operator update that follows.
    w = _refresh_membrane_jacobian!(ops, body, q)

    copyto!(ib.x, membrane_marker_positions(body.membrane, q; n=nb))

    @. ib.u = w * qdot

    for j in 1:(nb-1)
        ib.ds[j] = norm(ib.x[j+1] - ib.x[j])
    end
    if nb > 1
        ib.ds[end] = ib.ds[end-1]
    end

    _cache_panel_lengths!(ops, body, points)

    nothing
end

# ---------------------------------------------------------------------------
# Structure <-> fluid coupling
# ---------------------------------------------------------------------------

"""
    structure_to_fluid_displacement!(x_fluid, x_structure, body::SpringMassMembraneBody, ops)

Map a structural increment onto marker increments,

    δx_body = J(q) δq_interface

Only the interface degree of freedom contributes: every other structural DOF is
internal to the mass-spring chain and moves no markers. This is the port of the
original `spring_to_fluid_offset`.

Used for infinitesimal displacements and for velocities — **not** for current
positions, which come from [`membrane_marker_positions`](@ref).
"""
function structure_to_fluid_displacement!(
    x_fluid, x_structure, body::SpringMassMembraneBody, ops::SpringMassMembraneOperators
)
    δq = interface_displacement(body, x_structure)
    w = getfield(ops, :weights)
    # Bind the range outside the broadcast: inside `@.` the call itself would be
    # broadcast over `body`.
    r = deforming_point_range(body)

    @views @. x_fluid[r] = w * δq

    x_fluid
end

"""
    fluid_to_structure_force!(f_structure, f_fluid, body::SpringMassMembraneBody, ops)

Project the fluid load on the markers onto the structural degrees of freedom.

The generalised load is zero except at the interface DOF, where it is the
integrated normal force

    F_CS = Σⱼ (fⱼ · n) Δsⱼ

with `Δsⱼ` the **current** (deformed) panel lengths. This is the port of the
original `fluid_to_spring_force`.

`f_fluid` is the fluid traction on the body — force per unit length at each
marker, with the same sign convention as [`surface_force!`](@ref) — so
multiplying by `Δsⱼ` recovers a force. Consequently `F_CS` equals the total
hydrodynamic force on the membrane projected onto `n`.

!!! note
    This deliberately reproduces the original scalar projection rather than the
    consistent `Jᵀf`, so that the port can be checked against legacy results
    first.

    The integration weights are Immersa's current deformed panel lengths. They
    differ from the legacy ones in the final entry only — see the note on
    [`update_structure!`](@ref) — so `F_CS` differs from the legacy value by
    exactly `(f_end · n) (ds[end] - ds_legacy[end])`, which is up to a few
    percent at moderate deflection.
"""
function fluid_to_structure_force!(
    f_structure,
    f_fluid,
    body::SpringMassMembraneBody,
    ops::SpringMassMembraneOperators,
)
    n̂ = body.membrane.normal
    ds = getfield(ops, :ds)

    F_CS = zero(eltype(f_structure))
    for j in eachindex(f_fluid)
        F_CS += dot(f_fluid[j], n̂) * ds[j]
    end

    fill!(f_structure, 0)
    f_structure[interface_dof(body)] = F_CS

    f_structure
end

"""
    diatomic_phononic_material(curve; ds, align_normal, n_cell, m, k, kg=(0.0, 0.0),
                               first_spring, prescribed=NothingBody())

Build a complete FSI-ready diatomic phononic membrane in one call.

A thin convenience wrapper that composes the three existing layers and adds no
new behaviour of its own:

  - the chain from [`diatomic_phononic_material`](@ref) (dynamics),
  - the membrane from [`GaussianMembrane`](@ref) (kinematics),
  - joined into a [`SpringMassMembraneBody`](@ref) (FSI coupling).

This is the call the original `ImmersedBodies.jl` helper was meant to provide.
Use the layered form directly whenever finer control is wanted.
"""
function diatomic_phononic_material(
    curve;
    ds,
    align_normal,
    n_cell,
    m,
    k,
    kg=(0.0, 0.0),
    first_spring,
    sample=500,
    prescribed=NothingBody(),
)
    structure = diatomic_phononic_material(; n_cell, m, k, kg, first_spring)
    membrane = GaussianMembrane(curve; ds, align_normal, sample)

    SpringMassMembraneBody(; structure, membrane, prescribed)
end
