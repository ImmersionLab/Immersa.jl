# [Problem setup and state](@id api-init)

`src/init/` defines what a problem *is* and builds the solver that integrates it.

```
init/
├── problems.jl
└── state.jl
```

## Problems, couplers and the integrator

**`init/problems.jl`**:

- **Formulation tags**: [`FastIBPM`](@ref Immersa.FastIBPM) (streamfunction–vorticity),
  [`IBPM`](@ref Immersa.IBPM) (primitive variables) and
  [`IMAP`](@ref Immersa.IMAP) (primitive variables, no-slip by projection; static
  bodies only).
- **Freestream**: [`UniformFlow`](@ref Immersa.UniformFlow), a subtype of
  [`IrrotationalFlow`](@ref Immersa.IrrotationalFlow).
- **Problem**: [`IBProblem`](@ref Immersa.IBProblem) groups the grid, body, Reynolds
  number, freestream and formulation.
- **Couplers**, chosen from the body type:
  [`NothingCoupler`](@ref Immersa.NothingCoupler),
  [`PrescribedBodyCoupler`](@ref Immersa.PrescribedBodyCoupler) and
  [`FsiCoupler`](@ref Immersa.FsiCoupler). Each one carries its `B⁻¹` strategy,
  precomputed ([`CNAB_Binv_Precomputed`](@ref Immersa.CNAB_Binv_Precomputed)) or
  iterative ([`CNAB_Binv_Iterative`](@ref Immersa.CNAB_Binv_Iterative)). For `IMAP` it is
  the projector and the pressure-solve settings
  ([`IMAPCoupling`](@ref Immersa.IMAPCoupling)).
- **Integrator**: [`CNAB`](@ref Immersa.CNAB), built by `initial_sol`. It holds the
  clock, Adams–Bashforth weights, coupler and memory pools.

```@autodocs
Modules = [Immersa]
Pages   = ["init/problems.jl"]
```

## Solver state

**`init/state.jl`**: the formulation-specific unknowns, stored in `sol.state` so the
formulations never carry each other's fields.
[`FastIBPMState`](@ref Immersa.FastIBPMState) holds the vorticity and streamfunction
on every grid level, [`IBPMState`](@ref Immersa.IBPMState) the velocity and pressure,
and [`IMAPState`](@ref Immersa.IMAPState) the same without the boundary-force unknown. [`formulation_state`](@ref Immersa.formulation_state) builds the right
one, and [`initialize_fields!`](@ref Immersa.initialize_fields!) resets it.

```@autodocs
Modules = [Immersa]
Pages   = ["init/state.jl"]
```
