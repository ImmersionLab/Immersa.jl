using Immersa: DeltaYang3S, DeltaRoma
using Test
import CUDA, AMDGPU

include("tests.jl")
include("case_files.jl")
include("grouped_bodies.jl")

arrays = [Array]
# CUDA.functional() && push!(arrays, CUDA.CuArray)
# AMDGPU.functional() && push!(arrays, AMDGPU.ROCArray)

@info "Functional backends: $arrays"

@testset "Immersa.jl" verbose = true begin
    @testset "utils" Tests.test_utils()
    @testset "problems" Tests.test_problems()
    @testset "grouped bodies" GroupedBodyTests.run_all()
    @testset "case files" CaseFileTests.run_all()
    @testset "structural FSI" verbose = true begin
        @testset "types" Tests.test_structural_types()
        @testset "interface" Tests.test_structural_interface()
        @testset "operators" Tests.test_structural_operators()
        @testset "FsiCoupler" Tests.test_structural_coupler()
        @testset "initial_sol" Tests.test_structural_initial_sol()
        @testset "time step" Tests.test_structural_step()
    end
    @testset "spring-mass" verbose = true begin
        @testset "types" Tests.test_spring_mass_types()
        @testset "assembly" Tests.test_spring_mass_assembly()
        @testset "internal force" Tests.test_spring_mass_internal_force()
        @testset "Khat" Tests.test_spring_mass_khat()
        @testset "sensitivity" Tests.test_spring_mass_sensitivity()
        @testset "constant operators" Tests.test_spring_mass_constant_operators()
        @testset "deferred interface" Tests.test_spring_mass_deferred_interface()
    end
    @testset "membrane kinematics" verbose = true begin
        @testset "profile" Tests.test_membrane_profile()
        @testset "reference recovery" Tests.test_membrane_reference_recovery()
        @testset "vs ImmersedBodies.jl" Tests.test_membrane_against_old()
        @testset "jacobian FD" Tests.test_membrane_jacobian_fd()
        @testset "symmetry" Tests.test_membrane_symmetry()
        @testset "position vs displacement" Tests.test_membrane_position_vs_displacement()
        @testset "interface dof" Tests.test_membrane_interface_dof()
    end
    @testset "membrane body" verbose = true begin
        @testset "composition" Tests.test_membrane_body_composition()
        @testset "structure->fluid" Tests.test_membrane_body_structure_to_fluid()
        @testset "panel lengths" Tests.test_membrane_body_panel_lengths()
        @testset "force formula (shared ds)" Tests.test_membrane_body_force_formula()
        @testset "fluid->structure (full)" Tests.test_membrane_body_fluid_to_structure()
        @testset "update_structure!" Tests.test_membrane_body_update_structure()
        @testset "jacobian timing" Tests.test_membrane_body_jacobian_timing()
        @testset "FSI integration" Tests.test_membrane_body_integration()
    end
    @testset "construction" verbose = true begin
        @testset "diatomic expansion" Tests.test_diatomic_expansion()
        @testset "diatomic operators" Tests.test_diatomic_operators()
        @testset "membrane from curve" Tests.test_membrane_construction()
        @testset "align_normal" Tests.test_membrane_align_normal()
        @testset "composed helper" Tests.test_construction_composed()
    end
    @testset "operators" begin
        @testset "$δ" for δ in (DeltaYang3S(), DeltaRoma())
            Tests.test_delta_func(δ)
        end
        @testset "DeltaRoma moments" Tests.test_delta_roma()
    end
    @testset "operators $(nameof(array))" for array in arrays
        @testset "@loop" Tests.test_loop(array)
        @testset "FFT R2R" Tests.test_fft_r2r(array)
        @testset "$(replace(string(nameof(test)), r"^test_" => ""))" for test in [
            Tests.test_nonlinear
            Tests.test_rot
            Tests.test_curl
            Tests.test_divergence
            Tests.test_gradient
            Tests.test_velocity_boundary
            Tests.test_laplacian
            Tests.test_laplacian_bc
            Tests.test_divergence_bc
            Tests.test_Ainv
            Tests.test_Q
            Tests.test_B
            Tests.test_P
            Tests.test_B_imap
            Tests.test_B_imap_stretched
            Tests.test_imap_solve_stretched
            Tests.test_cnab_imap_stretched
            Tests.test_imap_setup
            Tests.test_cnab_imap
            Tests.test_imap_vs_ibpm
            Tests.test_laplacian_inv
            Tests.test_multidomain_coarsen
            Tests.test_multidomain_interpolate
            Tests.test_set_boundary
            Tests.test_multidomain_poisson
            Tests.test_regularization
            Tests.test_cnab
            # Tests.test_cnab_io
        ]
            @testset "$(nd)D" for nd in (2, 3)
                test(array, Val(nd))
            end
        end
    end
end
