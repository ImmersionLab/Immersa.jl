# -*- coding: utf-8 -*-
# %%
using Immersa
using Immersa: IMAP, rot!, grid_view
using KernelAbstractions: get_backend
using StaticArrays
using ProgressMeter
using OffsetArrays
using LinearAlgebra
using HDF5
using Printf
using Plots

# Flow around a stationary cylinder with IMAP on a STRETCHED grid — the
# far-field mesh of Taira & Colonius (2007) Table 1 Case A (Δx_min = 0.04,
# Δt = 0.005, n_b ≈ 78) at Re = 40. Their Table 2 gives C_D = 1.54 and
# l/d = 2.30.
#
# This is the case the stretched-grid work was for. `cylinder_IMAP.jl` runs the
# same physics on a compact uniform mesh, where the lateral boundaries sit at ±3
# instead of ±30 and the ~17% blockage biases C_D upward (IMAP and IBPM agree
# with each other there to 0.016%, but both land near 2.26 rather than 1.54).
# Reaching ±30 uniformly at Δx_min would need ~1500² cells; the stretched mesh
# does it in ~150².
#
# WHAT DIFFERS FROM THE UNIFORM IMAP RUN
#
#   * The viscous term is treated EXPLICITLY here, selected automatically by the
#     grid (`viscous = :euler`). A stretched `A = (1/Δt)M - ½L_sym` has no cheap
#     composable inverse, whereas explicit gives `Bᴺ = Δt M⁻¹` exactly — no
#     Neumann series, no truncation error, and a pressure operator
#     `B = Δt Gᵀ(P M⁻¹)G` that is symmetric positive definite by construction.
#     Requesting `viscous = :cn` on a stretched grid raises an error rather than
#     silently approximating an inverse that was never derived.
#
#     The price is a step-size limit: explicit diffusion needs
#     νΔt/Δx_min² < 1/(2N) = 0.25 in 2D. At the Case-A parameters this number is
#     0.078 — comfortably inside — so the explicit treatment costs nothing at the
#     paper's own time step. It is printed below; watch it if you refine Δx_min,
#     since the bound scales like Δx_min².
#
#   * The projector is mass-weighted, `P = I - M⁻¹R(RᵀM⁻¹R)⁻¹Rᵀ`, which is the
#     form that is self-adjoint in the inner product the finite-volume operators
#     are symmetric in. For a body inside the uniform core — as required here —
#     the mass is identically 1 over the body's stencils, so this reduces exactly
#     to the uniform projector. The weighting matters in the operators *around*
#     it, where the cell volume spans two orders of magnitude.
#
#   * The pressure solve is Jacobi-preconditioned (selected automatically on a
#     stretched grid), which cuts the CG iteration count by ~1.5x. IMAP has no
#     boundary-force unknown, so the preconditioner is simply the diagonal of the
#     pressure operator — there is no coupling block to handle.

# %%
const _FILEPATH = let f = @__FILE__
    isempty(f) ? PROGRAM_FILE : f
end
const CASE = isempty(_FILEPATH) ? "session" : first(splitext(basename(_FILEPATH)))
const SRCDIR = isempty(_FILEPATH) ? pwd() : dirname(_FILEPATH)
const OUTDIR = joinpath(SRCDIR, "figures", CASE)
mkpath(OUTDIR)

# %%
h = 0.04                    # Δx_min: the uniform core around the body
grid = StretchedGrid(;
    dx_min = h,
    core   = SA[-1.5 1.5; -1.5 1.5],     # uniform region; the body must lie inside
    growth = 1.13,                       # geometric cell growth (→ ~150² cells)
    extent = SA[-30.0 30.0; -30.0 30.0], # far field
)

# Zoom window for the vorticity animation (the full ±30 domain dwarfs the body).
plotlims = SA[-2.0 8.0; -3.0 3.0]

# %%
r = 0.5              # cylinder radius (diameter d = 1)
S = 2π * r
n_ib = round(Int, S / h)   # Δs ≈ Δx_min (Taira & Colonius §3.3); ≈ 78 for Case A
ds = S / n_ib

body = let
    x = map(range(0, 2π, n_ib + 1)[1:(end-1)]) do θ
        r * SA[cos(θ), sin(θ)]
    end
    StaticBody(x, fill(ds, n_ib))
end;

# %%
dt = 0.005               # the paper's Case-A time step
Re = 40.0
u0 = UniformFlow(t -> SA[1.0, 0.0])
prob = IBProblem(grid, body, Re, u0, IMAP())

@info "IMAP on a stretched grid" grid=Tuple(grid.n) cells=prod(grid.n) n_ib dt viscous_number=(dt/(2Re*h^2))*2 explicit_limit=0.25 CFL=dt/h

# %%
# Fresh vorticity ω = ∇×u from the physical velocity, for output/visualization.
function vorticity!(ω, sol)
    for i in eachindex(ω)
        fill!(ω[i], 0)
    end
    g = sol.prob.grid
    v = grid_view(ω, g, Loc_ω, ExcludeBoundary())
    rot!(v, sol.state.u_full, g)     # stretched curl
    ω
end

# Recirculation length l/d: the first sign change of u_x along the centreline
# behind the body, from the rear of the cylinder, scaled by d = 2r.
function wake_length(sol)
    g = sol.prob.grid
    u = sol.state.u_full[1]
    R = CartesianIndices(cell_axes(g, Loc_u(1), ExcludeBoundary()))
    i0, i1 = first(R)[1], last(R)[1]
    js = sort(unique(I[2] for I in R);
              by=j -> abs(coord(g, Loc_u(1), CartesianIndex(i0, j))[2]))[1:2]
    xs, us = Float64[], Float64[]
    for i in i0:i1
        x = coord(g, Loc_u(1), CartesianIndex(i, js[1]))[1]
        x > r || continue
        push!(xs, x)
        push!(us, (u[i, js[1]] + u[i, js[2]]) / 2)
    end
    k = findfirst(m -> us[m] < 0 && us[m+1] >= 0, 1:(length(us)-1))
    k === nothing && return NaN
    xr = xs[k] + (xs[k+1] - xs[k]) * (-us[k]) / (us[k+1] - us[k])
    (xr - r) / (2r)
end

# %%
function solution(file; tf, snapshot_freq)
    T = Float64
    sol = CNAB(prob; dt, delta=Immersa.DeltaYang3S2())
    st = sol.state

    @info "scheme selected by the grid" viscous=sol.coupler.Binv.viscous precond=nameof(typeof(sol.coupler.Binv.solve.precond))
    @info "initial no-slip residual" resid = noslip_residual(sol)

    # Re = 40 is steady (no shedding below Re ≈ 47), so no perturbation is
    # injected. The first step still carries the impulsive-start pressure impulse
    # (p ~ O(1/Δt)), so ignore the first few C_D samples.

    n_all = 1 + round(Int, tf / dt)
    i_snapshot = 1:snapshot_freq:n_all
    n_snapshot = length(i_snapshot)

    body_group = create_group(file, "body")
    create_dataset(body_group, "points", T, (2, length(body.x)))[:, :] = reduce(hcat, body.x)
    create_dataset(body_group, "lengths", T, (length(body.ds),))[:] = body.ds

    all_group = create_group(file, "all")
    t_all = create_dataset(all_group, "t", T, (n_all,))
    Cd = create_dataset(all_group, "Cd", T, (n_all,))
    Cl = create_dataset(all_group, "Cl", T, (n_all,))
    resid = create_dataset(all_group, "noslip", T, (n_all,))

    ωbuf = grid_zeros(get_backend(st.φ), grid, Loc_ω)

    snap = create_group(file, "snapshots")
    t_snapshot = create_dataset(snap, "t", T, (n_snapshot,))
    ux = create_dataset(snap, "ux", T, (size(st.u_full[1])..., n_snapshot))
    uy = create_dataset(snap, "uy", T, (size(st.u_full[2])..., n_snapshot))
    pr = create_dataset(snap, "p", T, (size(st.φ)..., n_snapshot))
    ωd = create_dataset(snap, "omega", T, (size(ωbuf[3])..., n_snapshot))
    write_attribute(ωd, "firstindex", collect(first.(axes(ωbuf[3]))))
    let (X, Y) = coord(grid, Loc_ω(3), (UnitRange.(axes(ωbuf[3]))...,))
        create_dataset(snap, "x_coords", T, (length(X[:, 1]),))[:] = X[:, 1]
        create_dataset(snap, "y_coords", T, (length(Y[:, 1]),))[:] = Y[:, 1]
    end

    @showprogress desc = "solving (IMAP, stretched)" for _ in 1:n_all
        step!(sol)

        f = surface_force_sum(sol)
        t_all[sol.i] = sol.t
        Cd[sol.i] = 2 * f[1]
        Cl[sol.i] = 2 * f[2]
        resid[sol.i] = noslip_residual(sol)

        if sol.i in i_snapshot
            i = 1 + (sol.i - first(i_snapshot)) ÷ step(i_snapshot)
            t_snapshot[i] = sol.t
            ux[:, :, i] = OffsetArrays.no_offset_view(st.u_full[1])
            uy[:, :, i] = OffsetArrays.no_offset_view(st.u_full[2])
            pr[:, :, i] = OffsetArrays.no_offset_view(st.φ)
            vorticity!(ωbuf, sol)
            ωd[:, :, i] = OffsetArrays.no_offset_view(ωbuf[3])
        end
    end

    @info "final state" Cd=Cd[end] l_over_d=wake_length(sol) noslip=resid[end] paper=(Cd=1.54, l_over_d=2.30)
end

# %%
soln_path = joinpath(SRCDIR, "$(CASE).h5")

if isfile(soln_path)
    @info "File already exists" soln_path
else
    h5open(soln_path, "cw") do file
        # C_D needs t ≈ 20-25 to settle at Re = 40. At ~2 s/step that is a few
        # hours; reduce `tf` for a quick qualitative look.
        solution(file; tf=25, snapshot_freq=200)
    end
end

# %%
# Vorticity animation. The stretched mesh has non-uniform coordinates, so the
# heatmap axes are the cell centres rather than a uniform range.
h5open(soln_path, "r") do file
    t = read(file["snapshots/t"])
    ω = file["snapshots/omega"]
    x = read(file["snapshots/x_coords"])
    y = read(file["snapshots/y_coords"])
    nt = length(t)

    ωlim = 5.0
    θ = range(0, 2π; length=200)
    cx, cy = r .* cos.(θ), r .* sin.(θ)

    anim = Animation()
    @showprogress for i in 1:nt
        p = plot(; legend=false, aspect_ratio=:equal, framestyle=:box)
        heatmap!(
            x, y, ω[:, :, i]';
            colormap=:bwr, clim=(-ωlim, ωlim),
            xlim=(plotlims[1, 1], plotlims[1, 2]), ylim=(plotlims[2, 1], plotlims[2, 2]),
        )
        plot!(Shape(cx, cy); color=:gray, lw=0)
        title!(@sprintf("IMAP stretched  Re=%d   t = %.2f", Re, t[i]))
        frame(anim, p)
    end
    gif(anim, joinpath(OUTDIR, "$(CASE)_vorticity.gif"); fps=15)
end

# %%
results = h5open(soln_path, "r") do soln
    (;
        t=read(soln["all/t"]),
        Cd=read(soln["all/Cd"]),
        Cl=read(soln["all/Cl"]),
        noslip=read(soln["all/noslip"]),
    )
end;

# Drag / lift history against the paper's far-field value — which this mesh can
# actually be compared with, unlike the compact uniform one.
p = plot(; xlabel="t", ylabel="", framestyle=:box, legend=:right, ylim=(0, 5))
plot!(p, results.t, results.Cd; color=:red, label="Cd")
plot!(p, results.t, results.Cl; color=:blue, label="Cl")
hline!(p, [1.54]; color=:black, linestyle=:dash, label="Taira & Colonius (Re=40)")
savefig(p, joinpath(OUTDIR, "$(CASE)_Cd_Cl.png"))

# The constraint diagnostic: a flat line at ~1e-15 is the point of IMAP.
q = plot(; xlabel="t", ylabel="‖Rᵀu − u_B‖∞", framestyle=:box, legend=false, yscale=:log10)
plot!(q, results.t, max.(results.noslip, 1e-18); color=:purple)
savefig(q, joinpath(OUTDIR, "$(CASE)_noslip.png"))

@info "final Cd" Cd_final = results.Cd[end] paper_ref = 1.54
@info "no-slip residual" max = maximum(results.noslip)
