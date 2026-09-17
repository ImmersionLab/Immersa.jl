"""
Kinematics of the compliant Gaussian membrane.

Maps a single scalar interface displacement `q` onto the motion of the Lagrangian
markers that discretise a compliant membrane:

    q  ->  deformed curve  ->  deformed arclength / material-point mapping
       ->  redistributed marker positions
       ->  material-point Jacobian dX/dq

This file is **pure geometry**: it knows nothing about the fluid solver, and
nothing about the structural dynamics that produce `q`. A complete structural
body composes a [`GaussianMembrane`](@ref) with a dynamics model such as
`SpringMassBody`.

Ported from `ImmersedBodies.jl` (`PointSpacing` and the `SpringedMembrane`
kinematics). The formulas — the Gaussian profile, the tanh stretch law, the
central-difference Jacobian — and the old sampling resolutions are reproduced
exactly; only the interpolation and root-finding are reimplemented so that the
port introduces no new package dependencies.
"""

# ---------------------------------------------------------------------------
# Small dependency-free numerical helpers
# ---------------------------------------------------------------------------
# The original used `Interpolations.Gridded(Linear())` and `Roots.find_zero`.
# Both are a handful of lines for the scalar, monotone problems needed here, so
# they are implemented locally rather than adding two dependencies.

"""
    _interp_linear(xs, ys, x)

Piecewise-linear interpolation of `ys` against the strictly increasing knots
`xs`, clamped to the end values outside the range. Equivalent to the
`Gridded(Linear())` interpolation used by the original implementation.
"""
function _interp_linear(xs, ys, x)
    n = length(xs)
    x <= xs[1] && return ys[1]
    x >= xs[n] && return ys[n]

    lo, hi = 1, n
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        if xs[mid] <= x
            lo = mid
        else
            hi = mid
        end
    end

    x0, x1 = xs[lo], xs[lo+1]
    x1 == x0 && return ys[lo]
    ys[lo] + (x - x0) * (ys[lo+1] - ys[lo]) / (x1 - x0)
end

"""
    _arclengths(f, n) -> (t, s)

Sample the curve `f` at `n+1` equally spaced parameters over `[0, 1]` and return
those parameters together with the cumulative chord length at each one.
"""
function _arclengths(f, n::Integer)
    ts = collect(range(0, 1, n + 1))
    xs = map(f, ts)

    T = eltype(eltype(xs))
    s = Vector{T}(undef, n + 1)
    s[1] = zero(T)
    for i in 1:n
        s[i+1] = s[i] + norm(xs[i+1] - xs[i])
    end

    (ts, s)
end

"""
    _curve_arclength(f; sample) -> Real

Total polyline arclength of the curve `f`, from `sample` segments.
"""
_curve_arclength(f; sample) = _arclengths(f, sample)[2][end]

"""
    _equalize_arclength(f; sample) -> (s_end, param)

Return the total arclength of `f` and a function `param(s)` mapping arclength
back to the curve parameter, so that sampling `param` at equally spaced `s`
distributes points evenly along the curve.
"""
function _equalize_arclength(f; sample)
    (t, s) = _arclengths(f, sample)
    (s[end], x -> _interp_linear(s, t, x))
end

# Below this shape parameter the stretch law is replaced by its analytic limit.
const _STRETCH_A_MIN = 1e-8

"""
    _stretch_shape(λ) -> a

Solve `λ·a·sech²(a/2) / (2·tanh(a/2)) = 1` for the shape parameter `a` of the
material-point stretch law, i.e. the condition that the mapping have unit slope
at both ends of the compliant section.

The left-hand side is `λ·h(a)` with `h(0) = 1` and `h` decreasing, so for a
stretch ratio `λ > 1` there is a unique positive root, found by bisection. For
`λ ≤ 1` (an unstretched membrane) the root is `a = 0` and the caller falls back
to the analytic limit.
"""
function _stretch_shape(λ::Real)
    a0 = zero(float(λ))
    λ <= 1 && return a0

    target = 1 / λ
    h(a) = a * sech(a / 2)^2 / (2 * tanh(a / 2))

    lo = a0
    hi = one(float(λ))
    while h(hi) > target
        hi *= 2
        hi > 1e6 && return hi
    end

    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        if h(mid) > target
            lo = mid
        else
            hi = mid
        end
    end

    (lo + hi) / 2
end

# ---------------------------------------------------------------------------
# Gaussian profile
# ---------------------------------------------------------------------------

"""
    membrane_profile(x) -> Real

The Gaussian shape function of the compliant membrane,

    g(x) = exp(-(3x)² / 2)

evaluated on `x ∈ [-1, 1]` across the compliant section, i.e. `x = 2s - 1` for a
curve parameter `s ∈ [0, 1]`. This is `membrane_distribution` in the original
`ImmersedBodies.jl` code and is reproduced exactly.

Note that `g(±1) = exp(-9/2) ≈ 0.0111` rather than zero: the profile does not
vanish at the ends of the compliant section. That is a property of the original
formulation and is deliberately preserved.
"""
membrane_profile(x) = exp(-(3x)^2 / 2)

# ---------------------------------------------------------------------------
# Membrane geometry
# ---------------------------------------------------------------------------

"""
    GaussianMembrane{T,C,V}

Reference geometry of a compliant membrane whose shape is set by a single scalar
interface displacement `q`.

The deformed curve is

    X(s, q) = Xundef(s) + q · n · g(s),    g(s) = exp(-(3(2s - 1))² / 2)

with `s ∈ [0, 1]` the reference curve parameter, `n` the interface normal and
`g` the Gaussian [`membrane_profile`](@ref).

This type carries geometry only — no masses, stiffnesses or degrees of freedom.
A structural body composes it with a dynamics model (e.g. `SpringMassBody`),
which supplies `q` through its interface degree of freedom.

# Fields
- `curve::C`             : Undeformed reference curve, callable as `curve(s)` for `s ∈ [0,1]`.
- `normal::SVector{2,T}` : Unit direction in which the interface displacement acts.
- `s_undef_end::T`       : Total arclength of the undeformed curve.
- `xref::V`              : Reference marker positions, equally spaced by arclength.

# Constructor
    GaussianMembrane(curve; n_markers | ds, normal | align_normal, sample=500)

`curve(s)` must return something convertible to an `SVector{2}`. Give exactly one
of each pair:

- `n_markers` — an explicit marker count; or `ds` — a target spacing, from which
  the count follows the original `partition` rule for an open curve,
  `round(Int, arclength/ds) + 1`.
- `normal` — the interface direction given outright (normalised here); or
  `align_normal` — a direction to *agree with*, from which the normal is derived
  from the reference polyline's secants (see [`_membrane_normals`](@ref)). The
  latter is the convenience path of the original `SpringedMembrane` constructor.

`sample` sets the resolution used for the undeformed arclength, and matches the
original implementation's default.
"""
struct GaussianMembrane{T,C,V<:AbstractVector{SVector{2,T}}}
    curve::C
    normal::SVector{2,T}
    s_undef_end::T
    xref::V
end

function GaussianMembrane(
    curve; n_markers=nothing, ds=nothing, normal=nothing, align_normal=nothing, sample=500
)
    (n_markers === nothing) == (ds === nothing) && throw(
        ArgumentError("give exactly one of `n_markers` or `ds` to set the marker count"),
    )
    (normal === nothing) == (align_normal === nothing) && throw(
        ArgumentError("give exactly one of `normal` or `align_normal` to set the normal"),
    )

    # An explicit normal fixes the scalar type, as it did before this
    # constructor grew the `align_normal` mode; the secant-derived normal is
    # computed from the reference markers and is always Float64.
    nrm0 = if normal === nothing
        nothing
    else
        v = SVector{2}(normal)
        norm(v) > 0 || throw(ArgumentError("`normal` must be a nonzero vector"))
        v / norm(v)
    end
    T = nrm0 === nothing ? Float64 : eltype(nrm0)

    f = let curve = curve
        s -> SVector{2,T}(curve(s))
    end
    s_undef_end = _curve_arclength(f; sample)

    nb = if n_markers === nothing
        ds > 0 || throw(ArgumentError("marker spacing `ds` must be positive; got $ds"))
        # The original's `partition` rule for an open curve.
        round(Int, s_undef_end / ds) + 1
    else
        n_markers
    end
    nb > 1 || throw(ArgumentError("a membrane needs at least two markers; got $nb"))

    xref = _distribute_by_arclength(f, nb; sample=16 * nb)
    nrm = nrm0 === nothing ? last(_membrane_normals(xref, align_normal)) : nrm0

    GaussianMembrane(f, nrm, T(s_undef_end), xref)
end

"""
    _membrane_normals(xref, align_normal) -> (normals, spring_normal)

Per-marker unit normals of the reference polyline, and the single direction the
interface displacement acts along.

Ported from the `SpringedMembrane` constructor of `ImmersedBodies.jl`. Normals
are the unit secants rotated by +90°, `(x, y) -> (-y, x)`, using a forward
secant at the first marker, a backward secant at the last, and a central secant
in between. The whole set is flipped if the normal at the *middle segment*
opposes `align_normal`, so a curve whose orientation varies still gets one
consistent global sign.

`spring_normal` is taken at index `nb ÷ 2` — integer division, reproducing the
original's `normals[end ÷ 2, :]`. For an odd marker count that is one short of
the true midpoint (index 4 of 9, not 5); this is preserved deliberately.
"""
function _membrane_normals(xref::AbstractVector{SVector{2,T}}, align_normal) where {T}
    nb = length(xref)
    nb > 1 || throw(ArgumentError("need at least two markers to define a normal"))

    rotate(v) = SVector{2,T}(-v[2], v[1])
    function secant(i1, i2)
        d = xref[i2] - xref[i1]
        n = norm(d)
        n > 0 || throw(ArgumentError("coincident markers at indices $i1, $i2"))
        d / n
    end

    a = SVector{2,T}(align_normal)
    i_mid = nb ÷ 2
    flip = dot(rotate(secant(i_mid, i_mid + 1)), a) < 0
    oriented(i1, i2) = flip ? -rotate(secant(i1, i2)) : rotate(secant(i1, i2))

    normals = Vector{SVector{2,T}}(undef, nb)
    normals[1] = oriented(1, 2)
    normals[nb] = oriented(nb - 1, nb)
    for i in 2:(nb-1)
        normals[i] = oriented(i - 1, i + 1)
    end

    (normals, normals[i_mid])
end

"""
    membrane_normals(membrane) -> Vector{SVector{2}}

Per-marker unit normals of the membrane's reference geometry, oriented to agree
with the membrane's interface normal.
"""
membrane_normals(membrane::GaussianMembrane) =
    first(_membrane_normals(membrane.xref, membrane.normal))

"""
    reference_panel_lengths(membrane) -> Vector

Reference panel lengths of the undeformed membrane, using the same convention as
the deformed lengths that `update_structure!` writes into `points.ds`: forward
differences with the trailing entry repeating its neighbour.
"""
function reference_panel_lengths(membrane::GaussianMembrane)
    x = membrane.xref
    n = length(x)
    ds = [norm(x[i+1] - x[i]) for i in 1:(n-1)]
    push!(ds, ds[end])
    ds
end

"""
    deformed_curve(membrane, q)

Return the deformed curve `s -> X(s, q)` for interface displacement `q`.
"""
function deformed_curve(membrane::GaussianMembrane, q)
    let membrane = membrane, q = q
        s -> membrane.curve(s) + q * membrane.normal * membrane_profile(2s - 1)
    end
end

"""
    deformed_arclength(membrane, q; sample=500) -> Real

Total arclength of the membrane at interface displacement `q`.
"""
deformed_arclength(membrane::GaussianMembrane, q; sample=500) =
    _curve_arclength(deformed_curve(membrane, q); sample)

"""
    membrane_stretch(membrane, q; sample=1000) -> Real

Ratio of deformed to undeformed arclength.

The `sample` default is the resolution used *inside* the material-point mapping
by the original code, which differs from the resolution used for the undeformed
arclength; both are preserved so the port reproduces the original numbers.
"""
membrane_stretch(membrane::GaussianMembrane, q; sample=1000) =
    _curve_arclength(deformed_curve(membrane, q); sample) / membrane.s_undef_end

# ---------------------------------------------------------------------------
# Material-point mapping
# ---------------------------------------------------------------------------

"""
    material_point_stretch(λ) -> (s_undef -> s_deform)

Return the mapping from undeformed to deformed normalised arclength for a
membrane stretched by the ratio `λ`.

The map is the tanh law of the original implementation,

    s ↦ λ (1 + tanh(a(s - ½)) / tanh(a/2)) / 2

with the shape parameter `a` chosen (see [`_stretch_shape`](@ref)) so that the
mapping has unit slope at both ends — material near the ends is unstretched, and
the stretch is concentrated where the membrane bulges. It satisfies
`f(0) = 0` and `f(1) = λ`.

For an unstretched membrane (`λ ≤ 1`, i.e. `a → 0`) the law degenerates to
`0/0`; the analytic limit `s ↦ λ s` is returned instead.
"""
function material_point_stretch(λ::Real)
    a = _stretch_shape(λ)
    a <= _STRETCH_A_MIN && return let λ = λ
        s -> λ * s
    end

    c = tanh(a / 2)
    let λ = λ, a = a, c = c
        s -> λ * (1 + tanh(a * (s - 0.5)) / c) / 2
    end
end

"""
    material_point_map(membrane, q; sample=1000) -> (s -> SVector{2})

Return the mapping from *undeformed* curve parameter to the current position of
that same material point on the deformed membrane.

A material point does not keep its curve parameter: as the membrane stretches it
slides tangentially. The mapping composes the stretch law
[`material_point_stretch`](@ref) with an arclength reparameterisation of the
deformed curve.

This is distinct from [`membrane_marker_positions`](@ref) — see that function.
"""
function material_point_map(membrane::GaussianMembrane, q; sample=1000)
    c = deformed_curve(membrane, q)
    (s_end, param) = _equalize_arclength(c; sample)
    stretch = material_point_stretch(s_end / membrane.s_undef_end)

    let c = c, param = param, stretch = stretch, s_end = s_end,
        s_undef_end = membrane.s_undef_end

        s -> c(param(clamp(stretch(s) * s_undef_end, 0, s_end)))
    end
end

"""
    material_point_jacobian(membrane, q; epsilon=1e-5, sample=1000) -> (s -> SVector{2})

Return `∂X_material/∂q`, the sensitivity of a material point's position to the
interface displacement, evaluated by the same central difference the original
implementation used:

    (X_material(q + ε) - X_material(q - ε)) / 2ε

This is the per-point Jacobian that maps an infinitesimal interface displacement
or velocity onto marker displacement or velocity:

    δx_body = J(q) δq,    u_body = J(q) q̇

At `q = 0` it reduces to `n · g(2s - 1)`, the Gaussian profile along the normal.
"""
function material_point_jacobian(membrane::GaussianMembrane, q; epsilon=1e-5, sample=1000)
    p1 = material_point_map(membrane, q - epsilon; sample)
    p2 = material_point_map(membrane, q + epsilon; sample)

    let p1 = p1, p2 = p2, epsilon = epsilon
        s -> (p2(s) - p1(s)) / (2 * epsilon)
    end
end

# ---------------------------------------------------------------------------
# Marker redistribution
# ---------------------------------------------------------------------------

"""
    _distribute_by_arclength(f, n; sample=16n) -> Vector{SVector{2}}

Place `n` points along the curve `f` at equal arclength spacing.
"""
function _distribute_by_arclength(f, n::Integer; sample=16 * n)
    (s_end, param) = _equalize_arclength(f; sample)
    [f(param(s)) for s in range(0, s_end, n)]
end

"""
    membrane_marker_positions(membrane, q; n=length(membrane.xref)) -> Vector{SVector{2}}

Current positions of the Lagrangian markers at interface displacement `q`.

Markers are redistributed to stay **equally spaced in deformed arclength**, as in
the original `spring_to_fluid_pos`; they do not retain their reference curve
parameter.

!!! warning "Not the Jacobian mapping"
    Marker positions come from equal-arclength redistribution, whereas
    [`material_point_jacobian`](@ref) follows material particles through the
    stretch law. The two differ — for a straight unit segment at `q = 0.2` the
    second of five markers sits at `x ≈ 0.2617` by redistribution but
    `x ≈ 0.2536` by material tracking. Marker positions must therefore be taken
    from this function, **not** approximated as `xref + J(q)·q`.
"""
membrane_marker_positions(membrane::GaussianMembrane, q; n=length(membrane.xref)) =
    _distribute_by_arclength(deformed_curve(membrane, q), n; sample=16 * n)

"""
    membrane_marker_offsets(membrane, q; n=length(membrane.xref)) -> Vector{SVector{2}}

Marker displacements relative to the reference positions, i.e.
[`membrane_marker_positions`](@ref) minus `membrane.xref`. This is the quantity
the original `spring_to_fluid_pos` wrote out.
"""
function membrane_marker_offsets(membrane::GaussianMembrane, q; n=length(membrane.xref))
    n == length(membrane.xref) || throw(
        ArgumentError(
            "offsets need one reference marker per marker; got n=$n for $(length(membrane.xref)) reference markers",
        ),
    )
    membrane_marker_positions(membrane, q; n) .- membrane.xref
end

"""
    deform_weights(membrane, q; n=length(membrane.xref), kwargs...) -> Vector{SVector{2}}

Per-marker Jacobian `∂X_material/∂q`, sampled at `n` equally spaced *reference*
parameters — the `deform_weights` of the original implementation.

Maps an interface displacement or velocity onto all markers at once:

    δx_body = deform_weights(membrane, q) .* δq
    u_body  = deform_weights(membrane, q) .* q̇
"""
function deform_weights(membrane::GaussianMembrane, q; n=length(membrane.xref), kwargs...)
    J = material_point_jacobian(membrane, q; kwargs...)
    [J(s) for s in range(0, 1, n)]
end
