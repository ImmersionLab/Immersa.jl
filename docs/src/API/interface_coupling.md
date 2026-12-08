# [Interface coupling](@id api-coupling)

`src/interface-coupling/` links the Eulerian grid and the Lagrangian markers. It is
where grid velocities are interpolated onto the body and body forces are spread back
onto the grid.

```
interface-coupling/
├── interface_coupling.jl
└── force_redistribution.jl
```

It is split into two files because of include order: `Reg` must be defined before
the `CNAB` struct (which has a `R<:Reg` type parameter), while the redistribution
helpers dispatch on `CNAB` and must come after it.

## Regularization

**`interface-coupling/interface_coupling.jl`**: the discrete delta functions
([`DeltaYang3S`](@ref Immersa.DeltaYang3S), [`DeltaYang3S2`](@ref Immersa.DeltaYang3S2),
[`DeltaRoma`](@ref Immersa.DeltaRoma)) and the [`Reg`](@ref Immersa.Reg) operator,
which stores their weights for the current marker positions. From these come the
interpolation `E` ([`interpolate_body!`](@ref Immersa.interpolate_body!)) and the
spreading `Eᵀ` ([`regularize!`](@ref Immersa.regularize!)). The file depends only on
the grid.

```@autodocs
Modules = [Immersa]
Pages   = ["interface-coupling/interface_coupling.jl"]
```

## Force redistribution

**`interface-coupling/force_redistribution.jl`**: conversion between the physical
body force `f` and the regularized force `f̃`, and the redistribution that keeps
spreading followed by interpolation consistent.

```@autodocs
Modules = [Immersa]
Pages   = ["interface-coupling/force_redistribution.jl"]
```
