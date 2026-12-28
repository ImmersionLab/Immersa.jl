"""
Lumped mass-spring structural model.

Defines a chain of point masses connected by linear springs, governed by

    M χ̈ + K χ = f,    M = diag(m),    K = Aᵀ diag(k) A + diag(kg)

This file provides the *structural dynamics* only. The kinematics that tie the
chain to immersed-boundary markers (marker positions, force projection) are a
separate concern and are deliberately not defined here — see the note on
[`SpringMassBody`](@ref).
"""

# ---------------------------------------------------------------------------
# Body
# ---------------------------------------------------------------------------

"""
    SpringMassBody{T,S} <: AbstractStructuralBody

A chain of `n` lumped masses connected by linear springs, with each mass
optionally tied to ground by a second spring.

The model is linear:

    M χ̈ + K χ = f

with a diagonal mass matrix and a stiffness assembled from a first-difference
operator `A`,

    M = diag(m)
    K = Aᵀ diag(k) A + diag(kg)

where `A[1,1] = 1` and, for `i = 2:n`, `A[i,i] = 1` and `A[i,i-1] = -1`. So
`k[i]` couples mass `i` to mass `i-1` (and `k[1]` ties mass 1 to ground), while
`kg[i]` grounds mass `i` directly. Because the model is linear, the internal
force is simply `Fint = K χ`, and both `M` and `K` are constant.

# Type parameters
- `T` : Scalar type (e.g. `Float64`).
- `S` : Vector type holding the per-mass properties.

# Fields
- `m::S`  : Lumped mass of each degree of freedom.
- `k::S`  : Spring constant coupling each mass to the previous one (`k[1]` to ground).
- `kg::S` : Grounded spring constant of each mass.

# Constructor
    SpringMassBody(; m, k, kg=zero(m))

All three vectors must be the same non-empty length, which is the number of
structural degrees of freedom.

!!! note "Structural dynamics only"
    This type currently implements only the *structural* half of the
    [`AbstractStructuralBody`](@ref) interface — `structural_scalar_type`,
    `structure_var_count`, `structural_operators`, `init_structure_operators!`,
    `update_structure_operators!` and `update_structure_bc!`.

    The geometric half that couples a structure to the fluid — `point_count`,
    `deforming_point_range`, `prescribed_point_range`, `prescribed_body`,
    `update_structure!`, `structure_to_fluid_displacement!` and
    `fluid_to_structure_force!` — is **not** defined, because this model has no
    marker geometry yet. Passing a `SpringMassBody` to `IBProblem`/`CNAB`
    therefore raises a `MethodError` naming the missing method, rather than
    silently running with invented geometry.
"""
struct SpringMassBody{T,S<:AbstractVector{T}} <: AbstractStructuralBody
    m::S
    k::S
    kg::S
end

function SpringMassBody(; m, k, kg=zero(m))
    n = length(m)
    if !(n == length(k) == length(kg))
        throw(
            DimensionMismatch(
                "m, k and kg must have equal lengths; got $(n), $(length(k)), $(length(kg))",
            ),
        )
    end
    n > 0 || throw(ArgumentError("SpringMassBody requires at least one degree of freedom"))

    SpringMassBody(m, k, kg)
end

"""
    structural_scalar_type(body::SpringMassBody{T}) -> Type{T}

Return the scalar type in which this mass-spring chain stores its state.
"""
structural_scalar_type(::SpringMassBody{T}) where {T} = T

"""
    structure_var_count(body::SpringMassBody) -> Int

Return the number of structural degrees of freedom — one per lumped mass.
"""
structure_var_count(body::SpringMassBody) = length(body.m)

"""
    interface_dof(body::SpringMassBody) -> Int

Index of the degree of freedom that drives the fluid interface — the **last**
mass in the chain.

This follows the convention of the original `ImmersedBodies.jl`, which indexed
the interface displacement as `χ[end]` throughout. Routing that choice through
this one function keeps it from being scattered as bare `end` indices, so a
model with a different interface DOF only has to add a method.
"""
interface_dof(body::SpringMassBody) = structure_var_count(body)

"""
    interface_displacement(body, χ)

The interface displacement `q` carried by the structural state vector `χ`, i.e.
the entry at [`interface_dof`](@ref).
"""
interface_displacement(body::SpringMassBody, χ) = χ[interface_dof(body)]

# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

"""
    SpringMassOperators{TM,TK,S,TKh1,TKh2} <: AbstractStructuralOperators

Operator container for a [`SpringMassBody`](@ref).

Unlike the co-rotational beam, `M` and `K` here are **constant**: they are
assembled once by [`init_structure_operators!`](@ref) and never rebuilt. The
effective stiffness `Khat` is likewise factorised once, since it depends only on
`K`, `M` and the (fixed) time step.

# Fields
- `M::TM`           : Diagonal mass matrix `diag(m)`.
- `K::TK`           : Stiffness matrix `Aᵀ diag(k) A + diag(kg)`.
- `Khat_temp::TKh1` : Buffer holding `K + (4/dt²)M`, consumed by the factorisation.
- `Khat::TKh2`      : LU factorisation of `K + (4/dt²)M`, used in the Newmark solve.
- `Fint::S`         : Internal elastic force `K χ`.
"""
@kwdef mutable struct SpringMassOperators{TM,TK,S,TKh1,TKh2} <: AbstractStructuralOperators
    M::TM
    K::TK
    Khat_temp::TKh1
    Khat::TKh2
    Fint::S
end

"""
    structural_operators(backend::CPU, body::SpringMassBody{T}) -> SpringMassOperators

Allocate the operator container for `body`.

Like the beam counterpart this only *allocates*: `M`, `K` and `Fint` are zero
until [`init_structure_operators!`](@ref) fills them.
"""
function structural_operators(::CPU, body::SpringMassBody{T}) where {T}
    n = structure_var_count(body)

    M = zeros(T, n, n)
    K = zeros(T, n, n)
    Fint = zeros(T, n)
    Khat_temp = Matrix{T}(I, n, n)
    Khat = lu(Khat_temp)

    SpringMassOperators(; M, K, Khat_temp, Khat, Fint)
end

"""
    update_M!(ops::SpringMassOperators, body::SpringMassBody)

Assemble the diagonal mass matrix `M = diag(m)`.
"""
function update_M!(ops::SpringMassOperators, body::SpringMassBody)
    ops.M .= 0
    for i in 1:structure_var_count(body)
        ops.M[i, i] = body.m[i]
    end

    nothing
end

"""
    update_K!(ops::SpringMassOperators, body::SpringMassBody)

Assemble the stiffness matrix

    K = Aᵀ diag(k) A + diag(kg)

with `A[1,1] = 1` and, for `i = 2:n`, `A[i,i] = 1`, `A[i,i-1] = -1`. `A` is
formed explicitly so the assembly can be read directly against that definition.
"""
function update_K!(ops::SpringMassOperators, body::SpringMassBody{T}) where {T}
    n = structure_var_count(body)

    A = zeros(T, n, n)
    A[1, 1] = one(T)
    for i in 2:n
        A[i, i] = one(T)
        A[i, i-1] = -one(T)
    end

    ops.K .= A' * Diagonal(body.k) * A
    for i in 1:n
        ops.K[i, i] += body.kg[i]
    end

    nothing
end

"""
    update_Fint!(ops::SpringMassOperators, body::SpringMassBody, state::StructuralState)

Compute the internal elastic force. The model is linear, so `Fint = K χ`.
"""
function update_Fint!(
    ops::SpringMassOperators, ::SpringMassBody, state::StructuralState
)
    mul!(ops.Fint, ops.K, state.χ)

    nothing
end

"""
    init_structure_operators!(ops, body::SpringMassBody, points, state, dt)

Assemble every operator for a mass-spring chain: the constant `M` and `K`, the
factorised effective stiffness `Khat = K + (4/dt²)M`, and the internal force.

`points` is accepted for interface compatibility and ignored — this model owns
no marker geometry (see [`SpringMassBody`](@ref)).
"""
function init_structure_operators!(
    ops::SpringMassOperators, body::SpringMassBody, points, state::StructuralState, dt
)
    update_M!(ops, body)
    update_K!(ops, body)
    update_Khat!(ops, dt)
    update_Fint!(ops, body, state)

    nothing
end

"""
    update_structure_operators!(ops, body::SpringMassBody, points, state, dt)

Refresh the state-dependent operators.

For this model only `Fint` depends on the state: `M` and `K` are constant, and
so is `Khat = K + (4/dt²)M` because the time step is fixed for the lifetime of a
`CNAB`. They are assembled and factorised once in
[`init_structure_operators!`](@ref) and deliberately not rebuilt here.
"""
function update_structure_operators!(
    ops::SpringMassOperators, body::SpringMassBody, points, state::StructuralState, dt
)
    update_Fint!(ops, body, state)

    nothing
end

"""
    update_structure_bc!(χ, body::SpringMassBody, i, t)

No-op: a mass-spring chain has no prescribed degrees of freedom. Grounding is
expressed through `k[1]` and `kg` in the stiffness matrix rather than by
constraining entries of `χ`.
"""
update_structure_bc!(χ, ::SpringMassBody, i, t) = nothing

# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------

"""
    diatomic_phononic_material(; n_cell, m, k, kg=(0.0, 0.0), first_spring) -> SpringMassBody

Build a diatomic phononic chain: `n_cell` unit cells of two alternating masses,
giving `2 n_cell` degrees of freedom.

Odd-numbered DOFs take the first entry of each pair and even-numbered DOFs the
second, so with `m = (m₁, m₂)`:

    m  = [m₁, m₂, m₁, m₂, …]
    k  = [k₁, k₂, k₁, k₂, …]
    kg = [kg₁, kg₂, kg₁, kg₂, …]

`first_spring` controls whether the chain is anchored at its start: when it is
`false`, `k[1]` is set to zero, detaching the first mass from ground (recall that
`A[1,1] = 1` couples DOF 1 to ground through `k[1]`). Nothing else changes.

Because the count is always even, the interface degree of freedom — the last one,
see [`interface_dof`](@ref) — always carries the *second* member of each pair.

Compose the result with a [`GaussianMembrane`](@ref) to obtain an FSI-ready
`SpringMassMembraneBody`.

# Arguments
- `n_cell::Int`         : Number of unit cells; the chain has `2 n_cell` DOFs.
- `m::NTuple{2}`        : The two alternating masses.
- `k::NTuple{2}`        : The two alternating coupling stiffnesses.
- `kg::NTuple{2}`       : The two alternating grounding stiffnesses (default `(0, 0)`).
- `first_spring::Bool`  : Whether the first mass is grounded through `k[1]`.

!!! note "Ported signature"
    The original `ImmersedBodies.jl` `diatomic_phononic_material` took a
    `Segments` as its first argument and forwarded it to a constructor that
    required a callable curve plus a mandatory `ds`, so it could not be called
    successfully. The parameter expansion below is that function's, unchanged;
    only the signature is made workable. Geometry is supplied separately, by
    composing with a membrane.
"""
function diatomic_phononic_material(;
    n_cell::Integer,
    m::NTuple{2,<:Real},
    k::NTuple{2,<:Real},
    kg::NTuple{2,<:Real}=(0.0, 0.0),
    first_spring::Bool,
)
    n_cell >= 1 || throw(ArgumentError("need at least one unit cell; got n_cell=$n_cell"))

    T = promote_type(eltype(m), eltype(k), eltype(kg), Float64)
    n_spring = 2 * n_cell

    mvec = Vector{T}(undef, n_spring)
    kvec = Vector{T}(undef, n_spring)
    kgvec = Vector{T}(undef, n_spring)

    (m1, m2) = m
    (k1, k2) = k
    (kg1, kg2) = kg
    for i1 in 1:2:n_spring
        i2 = i1 + 1
        mvec[i1] = m1
        mvec[i2] = m2
        kvec[i1] = k1
        kvec[i2] = k2
        kgvec[i1] = kg1
        kgvec[i2] = kg2
    end

    if !first_spring
        kvec[1] = zero(T)
    end

    SpringMassBody(; m=mvec, k=kvec, kg=kgvec)
end
