---
title: 'Immersa.jl: an auto-differentiable 2D/3D fluid-structure interaction solver'
authors:
- name: 'Nick O''Brien'
  affiliation: 1
  equal-contrib: true
- name: Arturo Machado Burgos
  orcid: 0000-0001-8327-7790
  affiliation: 2
  equal-contrib: true
- name: Azzurra Meo
  orcid: 0009-0007-0314-0104
  affiliation: 1
  equal-contrib: true
- name: Andres Goza
  orcid: 0000-0002-9372-7713
  affiliation: 1
  corresponding: true
  email: agoza@illinois.edu
affiliations:
- name: Department of Aerospace Engineering, The Grainger College of Engineering, University of Illinois Urbana-Champaign, USA
  index: 1
- name: Department of Mechanical Science and Engineering, The Grainger College of Engineering, University of Illinois Urbana-Champaign, USA
  index: 2
tags:
- Julia
- computational fluid dynamics
- fluid-structure interaction
- immersed boundary method
- automatic differentiation
- GPU computing
date: 9 December 2026
bibliography: paper.bib
---


Summary
=======

[`Immersa.jl`](https://github.com/ImmersionLab/Immersa.jl) is a Julia simulation package for problems where a moving or deforming body interacts with a surrounding fluid. Examples include flexible wings, vibrating structures, and engineered materials whose motion changes the surrounding flow. These problems are challenging because the fluid domain changes as the structure moves, and resolving this moving boundary can make conventional body-fitted mesh approaches expensive or difficult to automate.

`Immersa.jl` addresses this challenge using immersed boundary (IB) methods. In these methods, the fluid is solved on a fixed Cartesian grid while the immersed structure is represented by a set of Lagrangian points. The fluid and structure exchange force and velocity, allowing the solver to handle moving boundaries without regenerating the fluid mesh. The package implements the Immersed Boundary Projection Method (IBPM) of [@taira2007immersed] and [@colonius2008fast], together with the strongly coupled fluid-structure interaction (FSI) approach described in [@goza2017strongly].

The software is designed for research workflows involving, among other applications, fluid--metamaterial interaction (FMI), fundamental aerodynamic problems, and the development and assessment of novel IB methodologies,

providing support for prescribed structural motion in both two and three dimensions, as well as strongly coupled FSI in two dimensions. The framework enables execution on both CPUs and GPUs through backend-agnostic kernels and incorporates forward-mode automatic differentiation to facilitate sensitivity analysis and gradient-based workflows. Support for expanded automatic differentiation capabilities, such as reverse-mode differentiation, and extended GPU functionality, is planned for future releases.

Statement of need
=================

Many scientific questions involve the interaction between unsteady flows and moving structures. In biological locomotion, the motion of wings, fins, and flexible appendages can strongly affect thrust and efficiency. In aeroelasticity, compliant structures can deform in response to aerodynamic loading, changing lift, drag, and stability. In architected materials, local structural dynamics can be designed to interact with surrounding flows in ways that are difficult to predict without fully coupled FSI simulations.

These problems are especially difficult when the structure undergoes large motion or deformation. Body-fitted methods must track the moving boundary and often require remeshing or complex mesh-motion algorithms. IB methods avoid this by embedding the structure in a fixed fluid grid. This makes them attractive for studying moving-body flows, deformable structures, and parameterized design spaces.

`Immersa.jl` is intended for researchers studying incompressible flows involving prescribed or dynamically coupled immersed bodies. Its target users include researchers in computational fluid dynamics and FSI who develop numerical methods or perform high-fidelity flow--structure coupling in canonical configurations. The package is particularly aimed at workflows where the same solver must be run many times across design parameters, structural properties, or actuation protocols.

`Immersa.jl` addresses a central need by combining strongly coupled FSI, heterogeneous CPU/GPU execution, and support for automatic differentiation. These capabilities are important for emerging research directions such as gradient-based design, sensitivity analysis, resolvent-style analysis, and differentiable simulation of coupled FSI systems. The current release supports forward-mode automatic differentiation, which is useful for problems with a modest number of input parameters. Support for reverse differentiation and full backward differentiation remains a goal for future development.

State of the field
==================

Several Julia packages support immersed-boundary or Cartesian-grid flow simulation. 'WaterLily.jl' is a compact, differentiable, backend-agnostic incompressible flow solver that supports CPU and GPU execution and simulations involving moving bodies [@weymouth2025waterlily]. 'ImmersedLayers.jl' provides numerical tools and operators for solving partial differential equations on Cartesian grids with immersed interfaces [@eldredge2022method]. These packages provide important capabilities for immersed-boundary research and Julia-based CFD.

`Immersa.jl` was developed for a distinct need: a research-oriented immersed boundary solver focused on strongly coupled FSI, backend-portable execution, and differentiable programming workflows. Rather than targeting only prescribed motion or standalone flow simulation, `Immersa.jl` is designed around coupled FSI. This distinction matters for problems in which the structural motion is not known in advance but emerges from the interaction between aerodynamic loading, structural inertia, stiffness, damping, and constraints.

The decision to build `Immersa.jl` rather than contribute only to an existing package was motivated by the need for a solver tailored to the strongly coupled immersed boundary method. In particular, the code must expose the fluid solve, IB constraint enforcement, structural update, and coupling operators in a way that supports both high-performance execution and differentiable parameter studies. Existing packages provide valuable related functionality, but they do not directly provide clearly modularized and differentiable treatment of strongly coupled FSI systems.

Software design
===============

`Immersa.jl` is designed around three principles: separation of physical components, backend portability, and support for automatic differentiation. The fluid solver, IB operators, structural models, and time integration routines are implemented as modular components. This organization allows prescribed-motion and fully coupled FSI problems to share common infrastructure while supporting different physical models.

The package represents the fluid on a fixed Cartesian grid and immersed bodies as Lagrangian markers. This design avoids body-fitted remeshing and makes it easier to study large-amplitude body motion. The trade-off is that the solver must accurately transfer information between the Eulerian fluid grid and the Lagrangian body representation. `Immersa.jl` therefore emphasizes reusable interpolation, spreading, and constraint operators that define the coupling between the two discretizations.

Performance-critical operations are written using the `@loop` macro, which is a thin abstraction over `KernelAbstractions.jl` that compiles and dispatches parallel kernels from a single loop-like expression. For example, a field update written as

    @loop backend (I in CartesianIndices(u)) u[I] += u0

generates the appropriate kernel for whichever backend --- CPU threads or a GPU --- is active at runtime. A global `workgroup_size` reference can be tuned per architecture without touching call sites. Because every compute-intensive operation in the solver (curl, vorticity update, spreading, interpolation) is expressed through this same macro, switching execution targets requires no changes to the numerical code. This strategy is important for FSI research because parameter studies and design-space exploration often require many simulations. GPU execution enables larger studies, while CPU execution remains important for development, testing, and automatic-differentiation workflows.

Different physical scenarios, like a static body, a body with prescribed motion, and a fully coupled deformable body, would require meaningfully different time advancement strategies. Rather than branching on body type throughout the solver, `Immersa.jl` encapsulates the coupling logic in a hierarchy of coupler types (`AbstractCoupler`). For a static body, the body--fluid coupling matrix is assembled once and its Cholesky factorization is stored; subsequent time steps require only a cheap triangular solve. For a prescribed-motion body, the coupling matrix changes every step, so the system is solved iteratively with `BiCGStab` at each time step, warm-started from the previous solution. For a fully coupled deformable body, an outer iteration drives the fluid and structural solvers to a consistent state within each time step. All three cases pass through the same `step!` interface, so the time-integration loop is independent of the physical scenario.

The code also prioritizes compatibility with automatic differentiation. It avoids unnecessary mutation patterns and opaque solver components when possible, allowing forward-mode derivatives to propagate through selected simulations. This enables sensitivities of flow or FSI outputs with respect to input parameters such as body motion, material properties, or geometric parameters. Because forward-mode differentiation scales with the number of differentiated inputs, the current implementation is best suited to low- or moderate-dimensional parameter studies. Reverse-mode differentiation, including possible integration with `Enzyme.jl` [@moses2020instead], is planned future work.

Research impact statement
=========================

`Immersa.jl` is being developed as research infrastructure for the [ImmersionLab](https://immersionlab.github.io/) at the University of Illinois Urbana--Champaign. The package supports ongoing research on immersed-boundary methods, unsteady aerodynamics, and fluid--structure interaction.

The code implements the IBPM in two formulations: the primitive-variable formulation presented in @taira2007immersed and the streamfunction--vorticity formulation described in @colonius2008fast, with modifications under the case of fully coupled flow-structure interaction as detailed in @goza2017strongly. To verify the correctness of the implementation, we assess the solver against benchmark problems from the literature. The `examples` folder contains fourteen test cases, five of which have been validated against literature:

-   **Stationary rigid two-dimensional cylinder at $Re = 200$ and $Re=40$.** These cases are used to validate the solver for stationary rigid bodies. The results are compared against those reported in @taira2007immersed and show excellent agreement (see Table \ref{table_case_re40} and Table \ref{table_case_re200}).

-   **Prescribed-motion rigid two-dimensional cylinder at $Re = 40$.** This case assesses accuracy for rigid bodies undergoing imposed motion. The results are again compared against those reported in @taira2007immersed and @koumoutsakos1995high, with very good agreement (see Fig. \ref{fig_case2}).

-   **Waving flag at $Re = 1000$.** This case evaluates the solver for strongly coupled fluid--structure interaction. It can only be run using the streamfunction--vorticity formulation, as the primitive-variable formulation does not currently support fully coupled FSI. The results are compared against those reported in @goza2017strongly (see Table \ref{table_flag}).

-   **Stationary rigid three-dimensional sphere at $Re = 100$.** This case is used to validate the code in the context of rigid bodies in three dimensions. The results are compared against @kolahdouz2020immersed and @bale2021one and show very good agreement (see Table \ref{tab:sphere_cd} and Table \ref{tab:sphere_wake}).

`Immersa.jl` has been used to investigate aerodynamic flows interacting with compliant and architected surfaces, including fully coupled fluid--metamaterial interaction and prescribed surface actuation. In recent work, the solver supported high-fidelity simulations of a compliant aerodynamic surface coupled to a diatomic phononic material, enabling systematic investigation of how structural properties such as stiffness, resonance frequency, mass distribution, and response amplitude influence vortex shedding, aerodynamic loading, and structural dynamics [@ramakrishnan2026framework]. More recently, `Immersa.jl` was used to investigate the directional dependence of aerodynamic loading under localized normal and tangential surface actuation, demonstrating cross-directional aerodynamic responses and motivating the development of structural models with coupled normal and tangential deformation modes [@machadoburgos2027].

Additional ongoing projects use `Immersa.jl` to study optimal stiffness in flapping-wing systems and to develop and test new immersed-boundary projection methods. In particular, one such effort explores a novel formulation that projects the governing equations onto a manifold defined by the desired constraints [@balasubramanian2025interface]. The package's modular architecture makes it well suited for implementing and evaluating new numerical approaches, while its computational efficiency supports the repeated simulations required for these studies.


By combining strongly coupled FSI, backend-portable execution, and support for automatic differentiation, `Immersa.jl` provides a platform for reproducible studies of coupled fluid--structure systems. The package is intended not only as a simulation tool but also as a research vehicle for developing new numerical methods and differentiable analysis techniques for immersed-boundary FSI.

|Reference|$l/d$|$a/d$|$b/d$|$\theta$|$C_d$|
|---|---:|---:|---:|---:|---:|
|@coutanceau1977experimental $^\ast$|2.13|0.76|0.59|$53.8^\circ$|--|
|@tritton1959experiments $^\ast$|--|--|--|--|1.59|
|@dennis1970numerical|2.35|--|--|$53.8^\circ$|1.52|
|@linnick2005high|2.28|0.72|0.60|$53.6^\circ$|1.54|
|@taira2007immersed (Case A)|2.33|0.75|0.60|$54.1^\circ$|1.55|
|Present|2.40|0.77|0.62|$47^\circ$|1.55|

: Comparison of the steady-state wake dimensions and drag coefficient for flow over a cylinder at $Re = 40$: recirculation length $l/d$, streamwise position $a/d$ and spacing $b/d$ of the wake vortex centres, and separation angle $\theta$. Experimental studies are listed with ($\ast$). The `Immersa.jl` code was run twice, once using the streamfunction-vorticity formulation and once using the primitive-variable formulation, yielding identical results to the precision reported in the table. \label{table_case_re40}


| Reference | $St$ | $C_d$ | $C_l$ |
|---|---:|---:|---:|
| @belov1995new | 0.193 | $1.19 \pm 0.042$ | $\pm 0.64$ |
| @liu1998preconditioned | 0.192 | $1.31 \pm 0.049$ | $\pm 0.69$ |
| @lai2000immersed | 0.190 | -- | -- |
| @roshko1954development $^\ast$ | 0.19 | -- | -- |
| @linnick2005high | 0.197 | $1.34 \pm 0.044$ | $\pm 0.69$ |
| @taira2007immersed (Case B) | 0.196 | $1.35 \pm 0.048$ | $\pm 0.68$ |
| @taira2007immersed (Case C) | 0.195 | $1.34 \pm 0.047$ | $\pm 0.68$ |
| @taira2007immersed (Case D) | 0.197 | $1.36 \pm 0.043$ | $\pm 0.69$ |
| Present | 0.194 | $1.36 \pm 0.046$ | $\pm 0.69$ |

: Comparison of Strouhal number and coefficients of drag and lift for flow over a cylinder from experimental and numerical studies at $Re = 200$. Experimental study is listed with ($\ast$). The `Immersa.jl` code was run using the streamfunction-vorticity formulation. \label{table_case_re200}


| Reference | Amplitude | Frequency ($St$) |
|---|---:|---:|
| @connell2007flapping | $\pm 0.096$ | 0.93 |
| @gurugubelli2015self | $\pm 0.098$ | 0.95 |
| @goza2017strongly | $\pm 0.097$ | 0.94 |
| Present | $\pm 0.098$ | 0.98 |

: Amplitude and frequency (Strouhal number) of the transverse displacement of the flag's trailing edge for $Re = 1000$, $M_\rho = 0.075$, $K_B = 0.0001$ and $Fr = 0$. \label{table_flag}


![History of the drag coefficient of the body for Re = 40, run using both the streamfunction-vorticity (SV) and the primitive variable (PV) formulations, compared with numerical solutions from @taira2007immersed and @koumoutsakos1995high. \label{fig_case2}](figures/moving_cyl_re40_joss.pdf){width="75%"}

\newpage

| Reference | $C_D$ |
|---|---:|
| @fornberg1988steady | 1.0852 |
| @turton1986short $^\ast$ | 1.0994 |
| @fadlun2000combined | 1.0794 |
| @campregher2009computations | 1.1781 |
| @xu20083d | 1.15 |
| @kolahdouz2020immersed | 1.0920 |
| Present | 1.1178 |

: Drag coefficients for three-dimensional flow past a sphere at $Re=100$ determined by the present code and by several prior studies. Experimental study is listed with ($\ast$). The `Immersa.jl` code was run using the streamfunction-vorticity formulation. \label{tab:sphere_cd}


| Reference | $L_b/D$ | $x_c/D$ | $y_c/D$ |
|---|---:|---:|---:|
| @taneda1956experimental $^\ast$ | 0.80 | 0.74 | 0.28 |
| @johnson1999flow $^\ast$ | 0.88 | 0.75 | 0.29 |
| @tomboulides2000numerical | 0.88 | -- | -- |
| @mittal2008versatile | 0.84 | 0.742 | 0.278 |
| @bale2021one | 0.89 | 0.766 | 0.29 |
| Present | 0.89 | 0.764 | 0.293 |

: Geometry of the steady recirculation bubble behind a stationary sphere at $Re=100$, compared with data from the literature. All lengths are non-dimensionalized by the sphere diameter $D$. $L_b/D$ is the length of the recirculation bubble, while $x_c/D$ and $y_c/D$ are the streamwise and radial coordinates of the center of the toroidal vortex, measured from the center of the sphere. Experimental studies are listed with ($\ast$). The `Immersa.jl` code was run using the streamfunction-vorticity formulation. \label{tab:sphere_wake}


AI usage disclosure
===================

The authors are responsible for the overall project direction, software architecture, design decisions, and the original software implementation. Claude Opus 5.5 was used to assist with code refactoring and code generation. Generative AI was also used to assist with manuscript editing, proofreading and grammatical corrections. All AI-assisted code modifications and additions were reviewed, revised, and validated by the authors. Tests were conducted to assess the correctness and reliability of the software. The authors remain fully responsible for the final software implementation and manuscript content.

Acknowledgments
===============

We gratefully acknowledge support from the National Science Foundation under Award 2320875.

References
===============
