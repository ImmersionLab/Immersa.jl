# [Body domain](@id api-body)

`src/body_domain/` contains everything defined on the **Lagrangian** markers: the
body type hierarchy, the marker container, and every body model, prescribed or
deformable.

```
body_domain/
├── lagrangian_grid.jl
└── body_ops/
    ├── prescribed_bodies.jl
    ├── structural_bodies.jl
    ├── spring_mass_bodies.jl
    ├── membrane_kinematics.jl
    └── membrane_bodies.jl
```

The type hierarchy:

```
AbstractBody
├── AbstractPrescribedBody          motion known ahead of time
│   ├── AbstractStaticBody
│   │   ├── NothingBody
│   │   └── StaticBody
│   ├── AbstractMovingBody
│   │   └── MovingBody
│   └── GroupedPrescribedBody       several prescribed bodies at once
│                                   (StaticGroupedBody = all of them static)
└── AbstractStructuralBody          deformable, two-way coupled (FSI)
    ├── GeometricNonlinearBody
    ├── SpringMassBody
    └── SpringMassMembraneBody
```

## Lagrangian grid

**`body_domain/lagrangian_grid.jl`**: the root abstract types
([`AbstractBody`](@ref Immersa.AbstractBody),
[`AbstractStructuralBody`](@ref Immersa.AbstractStructuralBody),
[`AbstractStructuralOperators`](@ref Immersa.AbstractStructuralOperators)) and
[`BodyPoints`](@ref Immersa.BodyPoints), the container for marker positions,
velocities and quadrature weights. It also declares the generic functions of the
structural interface that every deformable model implements.

```@autodocs
Modules = [Immersa]
Pages   = ["body_domain/lagrangian_grid.jl"]
```

## Prescribed bodies

**`body_domain/body_ops/prescribed_bodies.jl`**: bodies whose motion is known ahead
of time. [`StaticBody`](@ref Immersa.StaticBody) never moves, and
[`MovingBody`](@ref Immersa.MovingBody) updates its markers from a user callback
every step. Several prescribed bodies can be combined with
[`GroupedPrescribedBody`](@ref Immersa.GroupedPrescribedBody).

```@autodocs
Modules = [Immersa]
Pages   = ["body_domain/body_ops/prescribed_bodies.jl"]
```

## Geometrically nonlinear beam

**`body_domain/body_ops/structural_bodies.jl`**: the thin elastic structure of
Goza & Colonius (2017). [`GeometricNonlinearBody`](@ref Immersa.GeometricNonlinearBody)
defines the body, and its operators (mass `M`, stiffness `K`, internal force `Fint`)
are updated every coupling iteration. This file also defines
[`StructuralState`](@ref Immersa.StructuralState) and
[`StructureBC`](@ref Immersa.StructureBC), which every structural model uses.

```@autodocs
Modules = [Immersa]
Pages   = ["body_domain/body_ops/structural_bodies.jl"]
```

## Spring–mass chain

**`body_domain/body_ops/spring_mass_bodies.jl`**: a lumped chain of point masses
joined by linear springs (`M χ̈ + K χ = f`). This file contains the structural
dynamics only. How the chain moves the markers is defined by the composed body in
`membrane_bodies.jl`.

```@autodocs
Modules = [Immersa]
Pages   = ["body_domain/body_ops/spring_mass_bodies.jl"]
```

## Gaussian membrane kinematics

**`body_domain/body_ops/membrane_kinematics.jl`**: pure geometry. It maps a scalar
interface displacement `q` to a deformed Gaussian profile, redistributes the markers
along the deformed arclength, and computes the Jacobian `dX/dq`. It knows nothing
about the fluid or about the dynamics that produce `q`.

```@autodocs
Modules = [Immersa]
Pages   = ["body_domain/body_ops/membrane_kinematics.jl"]
```

## Spring–mass membrane body

**`body_domain/body_ops/membrane_bodies.jl`**: combines a
[`SpringMassBody`](@ref Immersa.SpringMassBody) (dynamics) and a
[`GaussianMembrane`](@ref Immersa.GaussianMembrane) (kinematics) into
[`SpringMassMembraneBody`](@ref Immersa.SpringMassMembraneBody), an FSI-ready body
driven by `FsiCoupler`. The file also provides the
[`diatomic_phononic_material`](@ref Immersa.diatomic_phononic_material) constructor.

```@autodocs
Modules = [Immersa]
Pages   = ["body_domain/body_ops/membrane_bodies.jl"]
```
