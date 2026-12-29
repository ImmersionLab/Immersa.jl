# [Utilities](@id api-utils)

`src/utils/` contains self-contained helpers that know nothing about immersed
boundaries. The first four files are submodules of `Immersa`.

```
utils/
├── fft_r2r.jl         module Immersa.fft_r2r
├── offset_tuples.jl   module Immersa.offset_tuples
├── utilities.jl       module Immersa.utilities
├── array_pools.jl     module Immersa.array_pools
└── preconditioner.jl
```

## Real-to-real FFTs

**`utils/fft_r2r.jl`**: the sine and cosine transforms (`RODFT00`, `REDFT10`,
`REDFT01`) used by the spectral Laplacian solver. On the CPU it calls FFTW's
real-to-real plans directly. On GPU backends, which have no real-to-real FFTs, each
transform is emulated with an `rfft` plan and staging arrays.

```@autodocs
Modules = [Immersa, Immersa.fft_r2r]
Pages   = ["utils/fft_r2r.jl"]
```

## Offset tuples

**`utils/offset_tuples.jl`**: [`OffsetTuple`](@ref Immersa.offset_tuples.OffsetTuple),
a tuple indexed from an arbitrary offset. In 2D it lets the single vorticity
component be indexed as `ω[3]`, so 2D and 3D code can share the same indexing.

```@autodocs
Modules = [Immersa, Immersa.offset_tuples]
Pages   = ["utils/offset_tuples.jl"]
```

## General utilities

**`utils/utilities.jl`**: small vector and index helpers (`axisunit`, `otheraxes`,
`Vec`, `sumcross`), the [`@loop`](@ref Immersa.utilities.@loop) macro used to write
every grid kernel once for CPU and GPU, and
[`log_timestep`](@ref Immersa.utilities.log_timestep).

```@autodocs
Modules = [Immersa, Immersa.utilities]
Pages   = ["utils/utilities.jl"]
```

## Array pools

**`utils/array_pools.jl`**: [`ArrayPool`](@ref Immersa.array_pools.ArrayPool) hands
out reusable scratch arrays (`with_arrays`, `with_arrays_like`), so the time loop
allocates no new memory.

```@autodocs
Modules = [Immersa, Immersa.array_pools]
Pages   = ["utils/array_pools.jl"]
```

## Preconditioners

**`utils/preconditioner.jl`**: preconditioners for the CG solves of `IBPM`
(coupling step) and `IMAP` (pressure step). [`NoPreconditioner`](@ref Immersa.NoPreconditioner) is the default.
[`JacobiPreconditioner`](@ref Immersa.JacobiPreconditioner) uses an
approximate diagonal of the system matrix `B` and pays off on stretched grids, where the mass matrix spans several
orders of magnitude. To add a strategy, define a new `AbstractPreconditioner`
subtype and a [`preconditioner_Pl`](@ref Immersa.preconditioner_Pl) method.

```@autodocs
Modules = [Immersa]
Pages   = ["utils/preconditioner.jl"]
```
