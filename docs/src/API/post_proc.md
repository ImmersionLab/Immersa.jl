# [Post-processing](@id api-post)

**`src/post_proc/post_proc.jl`**: recovers physical surface forces from the solver
state ([`surface_force!`](@ref Immersa.surface_force!),
[`surface_force_sum`](@ref Immersa.surface_force_sum)) and serializes it to binary
checkpoints (`save`, `load!`). Case-file runs write these checkpoints as
`restart_<step>.bin`.

For field output (HDF5 snapshots and the force history) see `src/config/output.jl`
in [Case files](@ref api-config). For conversion to ParaView see
[Post-processing in ParaView](@ref).

```@autodocs
Modules = [Immersa]
Pages   = ["post_proc/post_proc.jl", "src/Immersa.jl"]
Filter  = t -> t !== Immersa
```
