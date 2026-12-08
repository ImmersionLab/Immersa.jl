# [Fluid domain](@id api-fluid)

`src/fluid_domain/` contains everything defined on the **Eulerian** (fluid) grid: the
grid types themselves and the operators that act on fields stored on them.

```
fluid_domain/
├── eulerian_grid.jl
└── fluid_ops/
    ├── kinematic_ops.jl
    ├── laplacian_solver.jl
    ├── multi_domain.jl
    └── stretched_domain.jl
```

## Eulerian grid

**`fluid_domain/eulerian_grid.jl`**: the staggered Cartesian grid used throughout
Immersa.

- Grid kinds and locations (`Primal`/`Dual`, `Node`/`Edge`, and the aliases `Loc_u`,
  `Loc_ω`, `Loc_p`) say *where* a quantity lives on the staggered grid.
- [`Grid`](@ref Immersa.Grid) is the uniform multi-level grid. Coordinates and
  spacing are queried through `coord`, `gridstep`, `cell_width` and
  `center_distance`, so operators never assume uniform spacing directly.
- Index helpers (`cell_axes`, `boundary_axes`, `edge_axes`) return interior or
  boundary ranges, and allocators (`grid_zeros`, `boundary_zeros`, `grid_view`)
  create correctly shaped field arrays.

```@autodocs
Modules = [Immersa]
Pages   = ["fluid_domain/eulerian_grid.jl"]
```

## Kinematic operators

**`fluid_domain/fluid_ops/kinematic_ops.jl`**: discrete differential operators
applied directly on the staggered grid.

- Streamfunction–vorticity: `nonlinear` (advection term u × ω), `rot` (ω = ∇ × u)
  and `curl` (u = ∇ × ψ).
- Primitive variables: `divergence` (∇ · u), `gradient` (∇p, with G = −Dᵀ) and the
  forward vector `laplacian` used inside the Taylor approximation of A⁻¹.

```@autodocs
Modules = [Immersa]
Pages   = ["fluid_domain/fluid_ops/kinematic_ops.jl"]
```

## Spectral Laplacian solver

**`fluid_domain/fluid_ops/laplacian_solver.jl`**: solves ∇²ψ = −ω spectrally on
each grid level with real-to-real FFTs (`utils/fft_r2r.jl`).
[`LaplacianPlan`](@ref Immersa.LaplacianPlan) stores the FFT plans and eigenvalues
of one component, and [`EigenbasisTransform`](@ref Immersa.EigenbasisTransform)
applies a function of the eigenvalues, such as the inverse Laplacian or the
implicit viscous operator. Used by `FastIBPM`.

```@autodocs
Modules = [Immersa]
Pages   = ["fluid_domain/fluid_ops/laplacian_solver.jl"]
```

## Multi-domain operators

**`fluid_domain/fluid_ops/multi_domain.jl`**: moves data between nested grid levels
for the multi-domain far-field treatment of Colonius & Taira (2008). Vorticity is
coarsened from fine to coarse levels and streamfunction boundary values are
interpolated from coarse to fine. `add_laplacian_bc!` corrects the right-hand side
for inter-level boundary conditions, and
[`multidomain_poisson!`](@ref Immersa.multidomain_poisson!) runs the full solve.

```@autodocs
Modules = [Immersa]
Pages   = ["fluid_domain/fluid_ops/multi_domain.jl"]
```

## Stretched grid

**`fluid_domain/fluid_ops/stretched_domain.jl`**: [`StretchedGrid`](@ref Immersa.StretchedGrid)
keeps a uniform core around the body, where the delta function needs uniform cells,
and grows the spacing geometrically outward, so the far-field boundaries can be
placed far away at low cost (Taira & Colonius, 2007, §5). The file also adds the
metric-aware versions of the grid queries and operators. Only the `IBPM`
formulation supports it.

```@autodocs
Modules = [Immersa]
Pages   = ["fluid_domain/fluid_ops/stretched_domain.jl"]
```
