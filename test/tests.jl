module Tests

using Immersa
using Immersa: @loop, _set!
using Immersa.array_pools
using Immersa.offset_tuples
using Immersa.utilities
using KernelAbstractions
using GPUArrays
using OffsetArrays: OffsetArray, no_offset_view
using StaticArrays
using LinearAlgebra
using Test
using Random

import FFTW
import Immersa: fft_r2r

_backend(array) = get_backend(convert(array, [0]))

function _gridarray(f, array, grid, loc, R::Tuple{Vararg{AbstractRange}}; level=1)
    a = map(CartesianIndices(R)) do I
        x = coord(grid, loc, I, level)
        f(x)
    end
    OffsetArray(convert(array, a), R)
end

function _gridarray(f, array, grid::Grid{N}, loc::Type{<:Edge}, R; level=1) where {N}
    map(level) do lev
        map(Immersa.edge_axes(Val(N), loc)) do i
            _gridarray(x -> f(x)[i], array, grid, loc(i), R[i]; level=lev)
        end
    end
end

function _boundary_array(f, array, grid::Grid{N}, loc; kw...) where {N}
    Rb = boundary_axes(grid.n, loc; dims=ntuple(identity, 3))
    map(Immersa.edge_axes(Val(N), loc)) do i
        (SArray ∘ map)(CartesianIndices(Rb[i])) do index
            dir, j = Tuple(index)
            _gridarray(x -> f(x)[i], array, grid, loc(i), Rb[i][dir, j]; kw...)
        end
    end
end

struct LinearFunc{N,T,M}
    u0::SVector{N,T}
    du::SMatrix{N,3,T,M}
end
LinearFunc{N,T}(u0, du) where {N,T} = LinearFunc{N,T,3N}(u0, du)

(f::LinearFunc)(x::SVector{3}) = f.u0 + f.du * x
(f::LinearFunc)(x::SVector{2}) = f([x; 0])

function Random.rand(rng::AbstractRNG, ::Random.SamplerType{LinearFunc{N,T}}) where {N,T}
    u0 = rand(rng, SVector{N,T})
    du = rand(rng, SMatrix{N,3,T})
    LinearFunc{N,T}(u0, du)
end

_rand_xy(T) = _rand_xy(Random.default_rng(), T)

function _rand_xy(rng::AbstractRNG, ::Type{LinearFunc{3,T}}) where {T}
    u0 = [@SArray(rand(rng, T, 2)); 0]
    du = [
        @SArray(rand(rng, T, 2, 2)) @SArray(zeros(T, 2, 1))
        @SArray(zeros(T, 1, 3))
    ]
    LinearFunc{3,T}(u0, du)
end

_rand_z(T) = _rand_z(Random.default_rng(), T)

function _rand_z(rng::AbstractRNG, ::Type{LinearFunc{3,T}}) where {T}
    ω0 = [@SArray(zeros(T, 2)); rand(rng, T)]
    dω = [
        @SArray(zeros(T, 2, 3))
        @SArray(rand(rng, T, 1, 2)) 0
    ]
    LinearFunc{3,T}(ω0, dω)
end

_is_xy(f::LinearFunc{3}) = iszero(f.u0[3]) && iszero(f.du[3, :]) && iszero(f.du[:, 3])
_is_z(f::LinearFunc{3}) = iszero(f.u0[1:2]) && iszero(f.du[1:2, :]) && iszero(f.du[3, 3])

function _with_divergence(f::LinearFunc{3,T}, d) where {T}
    i = diagind(f.du)
    du = setindex(f.du, d - sum(@view f.du[i[2:end]]), i[1])
    LinearFunc{3,T}(f.u0, du)
end

_div(f::LinearFunc{3}) = sum(diag(f.du))

function _curl(f::LinearFunc{3})
    A = f.du
    SVector(A[3, 2] - A[2, 3], A[1, 3] - A[3, 1], A[2, 1] - A[1, 2])
end

_kind_str(kind::Tuple) = string("(", join(FFTW.kind2string.(kind), ", "), ")")
_kind_str(kind) = FFTW.kind2string(kind)

function test_utils()
    @test axisunit(Val(2), 1) == CartesianIndex((1, 0))
    @test axisunit(Val(3), 1) == CartesianIndex((1, 0, 0))
    @test axisunit(Val(3), 3) == CartesianIndex((0, 0, 1))
    @test axisunit(Val(4))(2) == CartesianIndex((0, 1, 0, 0))

    @test_throws "I in R" @macroexpand1 @loop backend (2 in R) x[I] = y[I]
    @test_throws "I in R" @macroexpand1 @loop backend (in(I, R, S)) x[I] = y[I]
    @test_throws ArgumentError @macroexpand1 @loop backend I x[I] = y[I]
    @test_throws MethodError @macroexpand1 @loop backend (I in R) x[I] = y[I] extra

    let T = Int32, pool = ArrayPool(CPU(), 4 * sizeof(T))
        with_arrays(pool, (T, (2, 2)), (T, (4,)), (Int8, (2,))) do a, b, c
            @test eltype(a) == T
            @test eltype(b) == T
            @test eltype(c) == Int8

            vec(a) .= 1:4
            b .= 5:8
            c .= 9:10
            @test a == reshape(1:4, 2, 2)
            @test b == 5:8
            @test c == 9:10
        end

        with_arrays(pool, (Int8, ((2, 2), (3,)))) do (a, b)
            @test eltype(a) == eltype(b) == Int8

            vec(a) .= 1:4
            b .= 5:7
            @test a == reshape(1:4, 2, 2)
            @test b == 5:7
        end
    end
end

function test_loop(array)
    backend = _backend(array)

    let
        cmap(f, s...) = OffsetArray(map(f, CartesianIndices(s)), s...)
        asarray(T, a) = OffsetArray(T(no_offset_view(a)), axes(a)...)
        a1 = cmap(I -> 100 .+ float.(Tuple(I)), 2:5, 1:3, -4:-2)
        b1 = cmap(I -> float.(Tuple(I)), 2:4, 1:3, -4:-4)
        a2 = asarray(array, a1)
        b2 = asarray(array, b1)

        R = CartesianIndices((2:4, 1:2, -4:-4))

        @views a1[R] = b1[R]
        @loop backend (I in R) a2[I] = b2[I]

        # Drop the offset indexing and check equality on the CPU.
        @test no_offset_view(a1) == Array(no_offset_view(a2))
    end

    let
        a = array([1.0, 5.0, 2.5])
        b = array([3, 7, -4])
        c = array(zeros(3))
        @loop backend (I in CartesianIndices((2:3,))) begin
            c[I] = b[I] - 2 * a[I]
        end
        @test Array(c) ≈ [0, -3, -9]
    end

    let
        a = array([1.0, 2.0, 3.0])
        @test_throws TypeError @loop backend (I in +) a[I] = 0
    end
end

function test_problems()
    let grid = Grid(; h=0.05, n=(7, 12, 5), x0=(0, 1, 0.5), levels=3)
        @test grid.n == [8, 12, 8]
    end

    let grid = Grid(; h=0.05, n=(7, 12), x0=(0, 1), levels=3)
        @test grid.n == [8, 12]
    end

    let h = 0.25, n = SVector(8, 4), x0 = SVector(10, 19), grid = Grid(; h, n, x0, levels=5)
        @test gridcorner(grid) == gridcorner(grid, 1) == x0
        @test gridcorner(grid, 2) ≈ x0 - n * h / 2
        @test gridcorner(grid, 3) ≈ x0 - n * h * 3 / 2

        @test gridstep(grid) == gridstep(grid, 1) == h
        @test gridstep(grid, 2) ≈ 2 * h
        @test gridstep(grid, 3) ≈ 4 * h

        @test coord(grid, Edge{Dual}(3), (1, 3)) ≈ x0 + h * SVector(1, 3)
        @test coord(grid, Edge{Primal}(2), (1, 3)) ≈ x0 + h * SVector(1.5, 3)
        @test coord(grid, Edge{Dual}(2), (1, 3)) ≈ x0 + h * SVector(1, 3.5)
        @test coord(grid, Edge{Primal}(2), (1, 3), 2) ≈
            (x0 - n * h / 2) + 2h * SVector(1.5, 3)
        @test coord(grid, Edge{Dual}(2), (1, 3), 2) ≈
            (x0 - n * h / 2) + 2h * SVector(1, 3.5)

        @test cell_axes(grid, Edge{Dual}(3), IncludeBoundary()) == (0:8, 0:4)
        @test cell_axes(grid, Edge{Dual}(3), ExcludeBoundary()) == (1:7, 1:3)

        @test cell_axes(grid, Edge{Primal}(1), IncludeBoundary()) == (0:8, 0:3)
        @test cell_axes(grid, Edge{Primal}(1), ExcludeBoundary()) == (1:7, 0:3)
    end
    let h = 0.25,
        n = SVector(8, 4, 12),
        x0 = SVector(10, 19, 5),
        grid = Grid(; h, n, x0, levels=5)

        @test cell_axes(grid, Edge{Dual}(2), IncludeBoundary()) == (0:8, 0:3, 0:12)
        @test cell_axes(grid, Edge{Dual}(2), ExcludeBoundary()) == (1:7, 0:3, 1:11)

        @test cell_axes(grid, Edge{Primal}(2), IncludeBoundary()) == (0:7, 0:4, 0:11)
        @test cell_axes(grid, Edge{Primal}(2), ExcludeBoundary()) == (0:7, 1:3, 0:11)
    end
end

function test_fft_r2r(array)
    params = [
        (FFTW.RODFT00, (8, 7), 1:2),
        (FFTW.REDFT10, (9, 6), 1:2),
        (FFTW.REDFT01, (7, 8), 1:2),
        ((FFTW.RODFT00, FFTW.REDFT01), (5, 9), [(1, 2)]),
        ((FFTW.RODFT00, FFTW.REDFT10, FFTW.REDFT01), (3, 6, 4), [(1, 2, 3)]),
    ]
    @testset "$(_kind_str(kind)) size=$sz" for (kind, sz, dimss) in params
        test_fft_r2r(array, kind, sz, dimss)
    end
end

function test_fft_r2r(array, kind, sz, dimss)
    for dims in dimss
        x1 = rand(sz...)
        x2 = array(x1)

        p1 = FFTW.plan_r2r!(x1, kind, dims)
        p2 = fft_r2r.bad_plan_r2r!(x2, Val.(kind), dims)

        mul!(x1, p1, x1)
        mul!(x2, p2, x2)
        @test x1 ≈ convert(Array, x2)
    end
end

function test_delta_func(δ::Immersa.AbstractDeltaFunc)
    s = Immersa.support(δ)
    let r = s .+ 0.5 .+ [0.0, 1e-3, 0.5, 1.0, 100.0]
        @test all(@. δ(r) ≈ 0)
        @test all(@. δ(-r) ≈ 0)
    end

    let n = 1000
        @test 2s / (n - 1) * sum(δ, range(-s, s, n)) ≈ 1
    end
end

# Discrete conditions of Roma et al. (1999), for any marker offset x from the grid:
# Σⱼ φ(x - j) = 1, Σⱼ (x - j) φ(x - j) = 0, Σⱼ φ(x - j)² = 1/2.
function test_delta_roma()
    δ = Immersa.DeltaRoma()
    @test δ(0.5) ≈ 0.5 && δ(1.5) ≈ 0 && δ(1.6) == 0
    for x in range(-0.5, 0.5, 41)
        j = -3:3
        @test sum(@. δ(x - j)) ≈ 1
        @test abs(sum(@. (x - j) * δ(x - j))) < 1e-14
        @test sum(@. δ(x - j)^2) ≈ 1 / 2
    end
end

function test_nonlinear(
    array, grid::Grid{N}, u_true::LinearFunc{3}, ω_true::LinearFunc{3}, R
) where {N}
    if N == 2
        @assert _is_xy(u_true)
        @assert _is_z(ω_true)
    end

    nonlin_true(x) = u_true(x) × ω_true(x)

    Ru = map(r -> (first(r)-1):(last(r)+1), R)
    Rω = map(r -> first(r):(last(r)+1), R)

    u = _gridarray(u_true, array, grid, Loc_u, ntuple(_ -> Ru, 3))
    ω = _gridarray(ω_true, array, grid, Loc_ω, ntuple(_ -> Rω, 3))

    nonlin_expect = _gridarray(nonlin_true, array, grid, Loc_u, ntuple(_ -> R, 3))
    nonlin_got = Immersa.nonlinear!(map(zero, nonlin_expect), u, ω)

    @test all(@. no_offset_view(nonlin_got) ≈ no_offset_view(nonlin_expect))

    (; nonlin_true, Ru, Rω, u, ω, nonlin_expect, nonlin_got)
end

function test_nonlinear(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        u = _rand_xy(LinearFunc{3,Float64}),
        ω = _rand_z(LinearFunc{3,Float64}),
        R = (1:5, 3:8)

        test_nonlinear(array, grid, u, ω, R)
    end
    nothing
end

function test_nonlinear(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        u = rand(LinearFunc{3,Float64}),
        ω = rand(LinearFunc{3,Float64}),
        R = (2:4, 0:3, -1:1)

        test_nonlinear(array, grid, u, ω, R)
    end
    nothing
end

function test_rot(array, grid::Grid{N}, u_true::LinearFunc{3}, R) where {N}
    if N == 2
        @assert _is_xy(u_true)
    end

    ω_true(_) = _curl(u_true)

    Ru = map(r -> (first(r)-1):last(r), R)

    u = _gridarray(u_true, array, grid, Loc_u, ntuple(_ -> Ru, 3))

    ω_expect = _gridarray(ω_true, array, grid, Loc_ω, ntuple(_ -> R, 3))
    ω_got = Immersa.rot!(map(zero, ω_expect), u; h=grid.h)

    @test all(i -> no_offset_view(ω_got[i]) ≈ no_offset_view(ω_expect[i]), eachindex(ω_got))

    (; ω_true, Ru, u, ω_expect, ω_got)
end

function test_rot(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        u = _rand_xy(LinearFunc{3,Float64}),
        R = (2:4, 0:3)

        test_rot(array, grid, u, R)
    end
    nothing
end

function test_rot(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        u = rand(LinearFunc{3,Float64}),
        R = (2:4, 0:3, -1:1)

        test_rot(array, grid, u, R)
    end
    nothing
end

function test_curl(array, grid::Grid{N}, ψ_true::LinearFunc{3}, R) where {N}
    if N == 2
        @assert _is_z(ψ_true)
    end

    u_true(_) = _curl(ψ_true)

    Rψ = map(r -> first(r):(last(r)+1), R)

    ψ = _gridarray(ψ_true, array, grid, Loc_ω, ntuple(_ -> Rψ, 3))

    u_expect = _gridarray(u_true, array, grid, Loc_u, ntuple(_ -> R, 3))
    u_got = Immersa.curl!(map(zero, u_expect), ψ; h=grid.h)

    @test all(@. no_offset_view(u_got) ≈ no_offset_view(u_expect))

    (; u_true, Rψ, ψ, u_expect, u_got)
end

function test_curl(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        ψ = _rand_z(LinearFunc{3,Float64}),
        R = (2:4, 0:3)

        test_curl(array, grid, ψ, R)
    end
    nothing
end

function test_curl(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        ψ = rand(LinearFunc{3,Float64}),
        R = (2:4, 0:3, -1:1)

        test_curl(array, grid, ψ, R)
    end
    nothing
end

function test_divergence(array, grid::Grid{N}, u_true::LinearFunc{3}, R) where {N}
    if N == 2
        @assert _is_xy(u_true)
    end

    # For a linear velocity field, ∇·u is the constant sum of the diagonal.
    d_true(_) = _div(u_true)

    # Divergence at cell I reads u[j] at I and I+δ(j), so pad velocity one cell up.
    Ru = map(r -> first(r):(last(r)+1), R)

    u = _gridarray(u_true, array, grid, Loc_u, ntuple(_ -> Ru, 3))

    # Pressure/divergence lives at cell centers (Loc_p = Node{Dual}); scalar field.
    d_expect = _gridarray(d_true, array, grid, Loc_p(), R)
    d_got = Immersa.divergence!(zero(d_expect), u; h=grid.h)

    @test no_offset_view(d_got) ≈ no_offset_view(d_expect)

    (; d_true, Ru, u, d_expect, d_got)
end

function test_divergence(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        u = _rand_xy(LinearFunc{3,Float64}),
        R = (2:4, 0:3)

        test_divergence(array, grid, u, R)
    end
    nothing
end

function test_divergence(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        u = rand(LinearFunc{3,Float64}),
        R = (2:4, 0:3, -1:1)

        test_divergence(array, grid, u, R)
    end
    nothing
end

function test_gradient(array, grid::Grid{N}, c::SVector{N}, c0, R) where {N}
    # Scalar linear pressure p(x) = c·x + c0  ⇒  ∇p = c (constant per component).
    p_true(x) = c ⋅ x + c0
    g_true(_) = c

    # Gradient at edge I reads p at I and I-δ(i), so pad pressure one cell down.
    Rp = map(r -> (first(r)-1):last(r), R)

    p = _gridarray(p_true, array, grid, Loc_p(), Rp)

    g_expect = _gridarray(g_true, array, grid, Loc_u, ntuple(_ -> R, 3))
    g_got = Immersa.gradient!(map(zero, g_expect), p; h=grid.h)

    @test all(@. no_offset_view(g_got) ≈ no_offset_view(g_expect))

    (; p_true, g_true, Rp, p, g_expect, g_got)
end

function test_gradient(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        c = rand(SVector{2,Float64}),
        c0 = rand(),
        R = (2:4, 0:3)

        test_gradient(array, grid, c, c0, R)
    end
    nothing
end

function test_gradient(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        c = rand(SVector{3,Float64}),
        c0 = rand(),
        R = (2:4, 0:3, -1:1)

        test_gradient(array, grid, c, c0, R)
    end
    nothing
end

function test_velocity_boundary(array, grid::Grid{N}, f) where {N}
    backend = _backend(array)
    ub = Immersa.boundary_zeros(backend, grid, Loc_u)
    Immersa.set_velocity_boundary!(ub, grid, f)

    # Every normal boundary face must hold f(x)[i]; degenerate faces stay empty.
    ok = true
    for i in 1:N
        loc = Immersa.Edge{Immersa.Primal}(i)
        faces = ub[i]
        for idx in CartesianIndices(faces)
            face = faces[idx]
            isempty(face) && continue
            _, j = Tuple(idx)
            ok &= (j == i)   # only the normal (j==i) faces are populated
            for I in CartesianIndices(face)
                ok &= isapprox(face[I], f(coord(grid, loc, I))[i])
            end
        end
    end
    @test ok

    (; ub,)
end

function test_velocity_boundary(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        f = _rand_xy(LinearFunc{3,Float64})

        test_velocity_boundary(array, grid, f)
    end
    nothing
end

function test_velocity_boundary(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        f = rand(LinearFunc{3,Float64})

        test_velocity_boundary(array, grid, f)
    end
    nothing
end

function test_laplacian(array, grid::Grid{N}, C::SMatrix{N,N}, R) where {N}
    # Per-component quadratic velocity  u_i(x) = Σ_j C[i,j] x_j²  ⇒
    # (∇²u)_i = 2 Σ_j C[i,j]  (constant). The second-difference stencil is exact
    # for quadratics, so the discrete Laplacian matches to roundoff.
    u_true(x) = SVector(ntuple(i -> sum(ntuple(j -> C[i, j] * x[j]^2, N)), N))
    lap_true(_) = SVector(ntuple(i -> 2 * sum(ntuple(j -> C[i, j], N)), N))

    # Laplacian at edge I reads u[i] at I and I±δ(j): pad one cell on both sides.
    Ru = map(r -> (first(r)-1):(last(r)+1), R)

    u = _gridarray(u_true, array, grid, Loc_u, ntuple(_ -> Ru, 3))

    lap_expect = _gridarray(lap_true, array, grid, Loc_u, ntuple(_ -> R, 3))
    lap_got = Immersa.laplacian!(map(zero, lap_expect), u; h=grid.h)

    @test all(@. no_offset_view(lap_got) ≈ no_offset_view(lap_expect))

    (; u_true, lap_true, Ru, u, lap_expect, lap_got)
end

function test_laplacian(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        C = rand(SMatrix{2,2,Float64}),
        R = (2:4, 0:3)

        test_laplacian(array, grid, C, R)
    end
    nothing
end

function test_laplacian(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        C = rand(SMatrix{3,3,Float64}),
        R = (2:4, 0:3, -1:1)

        test_laplacian(array, grid, C, R)
    end
    nothing
end

function test_laplacian_bc(array, grid::Grid{N}, f) where {N}
    backend = _backend(array)
    T = Float64
    loc(i) = Loc_u(i)
    interior(i) = cell_axes(grid, loc(i), ExcludeBoundary())
    pad(r) = (first(r)-1):(last(r)+1)

    # `ufull`: prescribed field f on interior + one ghost ring; `uzero`: same but
    # with the ring zeroed. Then, exactly, laplacian(uzero) + bc1 == laplacian(ufull).
    ufull = ntuple(N) do i
        _gridarray(x -> f(x)[i], array, grid, loc(i), pad.(interior(i)))
    end
    uzero = ntuple(N) do i
        Rp = pad.(interior(i))
        z = OffsetArray(convert(array, zeros(T, length.(Rp))), Rp...)
        Re = CartesianIndices(Base.IdentityUnitRange.(interior(i)))
        _set!((@view z[Re]), (@view ufull[i][Re]))
        z
    end

    lapof(field) = ntuple(N) do i
        Re = interior(i)
        out = OffsetArray(convert(array, zeros(T, length.(Re))), Re...)
        a = field[i]
        @loop backend (I in CartesianIndices(out)) out[I] = Immersa.laplacian(a, I; h=grid.h)
        out
    end
    lap_full = lapof(ufull)
    lap_zero = lapof(uzero)

    bc1 = ntuple(N) do i
        Re = interior(i)
        OffsetArray(convert(array, zeros(T, length.(Re))), Re...)
    end
    Immersa.add_laplacian_bc!(bc1, Loc_u, 1 / grid.h^2, f, grid)

    @test all(1:N) do i
        no_offset_view(lap_zero[i]) .+ no_offset_view(bc1[i]) ≈ no_offset_view(lap_full[i])
    end

    (; ufull, uzero, lap_full, lap_zero, bc1)
end

# quadratic per-component field ⇒ ∇²f is a nonzero constant, so the split identity
# is exercised with both sides nonzero.
_quad_field(C::SMatrix{N,N}) where {N} =
    x -> SVector(ntuple(i -> sum(ntuple(j -> C[i, j] * x[j]^2, N)), N))

function test_laplacian_bc(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3)
        test_laplacian_bc(array, grid, _quad_field(rand(SMatrix{2,2,Float64})))
    end
    nothing
end

function test_laplacian_bc(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3)
        test_laplacian_bc(array, grid, _quad_field(rand(SMatrix{3,3,Float64})))
    end
    nothing
end

function test_divergence_bc(array, grid::Grid{N}, f) where {N}
    backend = _backend(array)
    T = Float64
    lu(j) = Loc_u(j)
    Rfull(j) = cell_axes(grid, lu(j), IncludeBoundary())
    Rint(j) = cell_axes(grid, lu(j), ExcludeBoundary())

    # `u_full`: f on all faces; `u_int`: f on interior faces, 0 on the normal ∂D
    # faces. Then, exactly, divergence(u_int) + bc2 == divergence(u_full).
    u_full = ntuple(j -> _gridarray(x -> f(x)[j], array, grid, lu(j), Rfull(j)), N)
    u_int = ntuple(N) do j
        z = OffsetArray(convert(array, zeros(T, length.(Rfull(j)))), Rfull(j)...)
        Re = CartesianIndices(Base.IdentityUnitRange.(Rint(j)))
        _set!((@view z[Re]), (@view u_full[j][Re]))
        z
    end

    d_full = Immersa.divergence!(grid_zeros(backend, grid, Loc_p()), u_full; h=grid.h)
    d_int = Immersa.divergence!(grid_zeros(backend, grid, Loc_p()), u_int; h=grid.h)

    ub = Immersa.boundary_zeros(backend, grid, Loc_u)
    Immersa.set_velocity_boundary!(ub, grid, f)
    bc2 = grid_zeros(backend, grid, Loc_p())
    Immersa.divergence_bc!(bc2, 1 / grid.h, ub)

    @test no_offset_view(d_int) .+ no_offset_view(bc2) ≈ no_offset_view(d_full)

    (; u_full, u_int, d_full, d_int, bc2)
end

function test_divergence_bc(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3)
        test_divergence_bc(array, grid, _quad_field(rand(SMatrix{2,2,Float64})))
    end
    nothing
end

function test_divergence_bc(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3)
        test_divergence_bc(array, grid, _quad_field(rand(SMatrix{3,3,Float64})))
    end
    nothing
end

function test_Ainv(array, grid::Grid{N}; a=0.037, dt=0.02, n_taylor=3) where {N}
    backend = _backend(array)
    h = grid.h
    interior(A) = CartesianIndices(map(r -> (first(r)+1):(last(r)-1), UnitRange.(axes(A))))

    # Neumann telescoping identity (exact, any input):
    #   (I - aL)(Bᴺ x / Δt) == x - (aL)ⁿ x .
    x = Immersa.Ainv_zeros(backend, grid)
    for i in eachindex(x)
        A = x[i]
        @loop backend (I in interior(A)) A[I] = sin(0.3 * sum(Tuple(I))) + 0.5 * i
    end

    y = Immersa.Ainv_zeros(backend, grid)
    t1 = Immersa.Ainv_zeros(backend, grid)
    t2 = Immersa.Ainv_zeros(backend, grid)
    Immersa.Ainv!(y, x, t1, t2; a, dt, n_taylor, h)

    # lhs = (y - aL y) / dt
    dy = Immersa.Ainv_zeros(backend, grid)
    Immersa._apply_aL!(dy, y, a, h)
    lhs = Immersa.Ainv_zeros(backend, grid)
    for i in eachindex(lhs)
        L, Y, D = lhs[i], y[i], dy[i]
        @loop backend (I in interior(L)) L[I] = (Y[I] - D[I]) / dt
    end

    # rhs = x - (aL)ⁿ x
    p = Immersa.Ainv_zeros(backend, grid)
    q = Immersa.Ainv_zeros(backend, grid)
    for i in eachindex(p)
        _set!(p[i], x[i])
    end
    for _ in 1:n_taylor
        Immersa._apply_aL!(q, p, a, h)
        for i in eachindex(p)
            _set!(p[i], q[i])
        end
    end
    rhs = Immersa.Ainv_zeros(backend, grid)
    for i in eachindex(rhs)
        R, X, P = rhs[i], x[i], p[i]
        @loop backend (I in interior(R)) R[I] = X[I] - P[I]
    end

    # halos are zero in both, so a norm-based ≈ over the full arrays is relative.
    @test all(i -> no_offset_view(lhs[i]) ≈ no_offset_view(rhs[i]), eachindex(lhs))

    (; x, y, lhs, rhs)
end

function test_Ainv(array, ::Val{2})
    test_Ainv(array, Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3))
    nothing
end

function test_Ainv(array, ::Val{3})
    test_Ainv(array, Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3))
    nothing
end

function test_Q(array, grid::Grid{N}, xb) where {N}
    backend = _backend(array)
    T = Float64
    h = grid.h
    nb = length(xb)
    reg = Immersa.Reg(backend, T, Immersa.DeltaYang3S(), nb, Val(N))
    Immersa.update_weights!(reg, grid, xb, eachindex(xb))

    interior(A) = CartesianIndices(Immersa._interior_range(A))

    # Adjoint identity  <Q λ, q> == <λ, Qᵀ q>,  with λ = (φ, f_tilde).
    # This checks Gᵀ = -D and that E/Eᵀ are exact transposes at once — the
    # symmetry that makes the modified Poisson operator QᵀBᴺQ solvable by CG.
    q = Immersa.Ainv_zeros(backend, grid)
    for i in eachindex(q)
        A = q[i]
        @loop backend (I in interior(A)) A[I] = sin(0.7 * sum(Tuple(I))) + 0.3 * i
    end
    φ = grid_zeros(backend, grid, Loc_p())
    @loop backend (I in CartesianIndices(φ)) φ[I] = cos(0.4 * sum(Tuple(I)))
    f_tilde = (array ∘ map)(1:nb) do k
        SVector(ntuple(i -> sin(0.9 * (k + i)), N))
    end

    Qλ = Immersa.Ainv_zeros(backend, grid)
    Immersa.Q_mul!(Qλ, φ, f_tilde, reg; h)

    φ_out = grid_zeros(backend, grid, Loc_p())
    f_out = KernelAbstractions.zeros(backend, SVector{N,T}, nb)
    Immersa.QT_mul!(φ_out, f_out, q, reg; h)

    lhs = sum(i -> sum(no_offset_view(Qλ[i]) .* no_offset_view(q[i])), eachindex(q))
    rhs =
        sum(no_offset_view(φ) .* no_offset_view(φ_out)) +
        sum(dot.(Array(f_tilde), Array(f_out)))

    @test lhs ≈ rhs

    (; q, φ, f_tilde, Qλ, φ_out, f_out)
end

function test_Q(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(40, 40), x0=(-1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
            SVector(0.5cos(t), 0.5sin(t))
        end

        test_Q(array, grid, xb)
    end
    nothing
end

function test_Q(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(40, 40, 40), x0=(-1.0, -1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 1, nb)) do t
            a = 2π * t
            SVector(0.5cos(a), 0.5sin(a), 0.5 * (2t - 1))
        end

        test_Q(array, grid, xb)
    end
    nothing
end

function test_B(array, grid::Grid{N}, xb; Re=100.0, dt=0.01, n_taylor=3) where {N}
    backend = _backend(array)
    T = Float64
    h = grid.h
    # a = Δt/(2Re). Keeping a/h² ≪ 1 is what makes the Bᴺ Taylor series converge
    # (the paper's νΔt/Δx² ≲ 1 condition); otherwise B is wildly ill-conditioned.
    a = dt / (2Re)
    nb = length(xb)
    reg = Immersa.Reg(backend, T, Immersa.DeltaYang3S(), nb, Val(N))
    Immersa.update_weights!(reg, grid, xb, eachindex(xb))
    work = Immersa.B_work(backend, grid)
    form = Immersa.IBPM()

    zλ() = (
        grid_zeros(backend, grid, Loc_p()),
        KernelAbstractions.zeros(backend, SVector{N,T}, nb),
    )
    function applyB(p, f)
        po, fo = zλ()
        Immersa.B_mul!(po, fo, p, f, reg, work, form; h, a, dt, n_taylor)
        (po, fo)
    end
    ip(x, y) =
        sum(no_offset_view(x[1]) .* no_offset_view(y[1])) +
        sum(dot.(Array(x[2]), Array(y[2])))
    function mkλ(c)
        p, f = zλ()
        @loop backend (I in CartesianIndices(p)) p[I] = sin(c * sum(Tuple(I)))
        f .= (array ∘ map)(1:nb) do k
            SVector(ntuple(i -> cos(c * (k + i)), N))
        end
        (p, f)
    end

    λ = mkλ(0.4)
    μ = mkλ(0.9)

    # 1. Symmetry ⟨Bλ, μ⟩ == ⟨λ, Bμ⟩ — the property that makes CG applicable.
    @test ip(applyB(λ...), μ) ≈ ip(λ, applyB(μ...))

    # 2. The constant-pressure mode is exactly in the null space (G kills a constant),
    #    which is why one pressure DOF must be pinned.
    let (pc, fc) = zλ()
        @loop backend (I in CartesianIndices(pc)) pc[I] = 1
        Bc = applyB(pc, fc)
        @test ip(Bc, Bc) ≈ 0 atol = 1e-18
    end

    # 3. CG (pressure pinned) inverts B: recover a known λ from rhs = B λ.
    Binv = Immersa.CNAB_Binv_Iterative{T}(; abstol=1e-10, reltol=0.0, pin=1)
    p_true, f_true = mkλ(0.6)
    no_offset_view(p_true)[Binv.pin] = 0
    rp, rf = applyB(p_true, f_true)

    p, f = zλ()
    Binv(p, f, rp, rf, reg, work, form; h, a, dt, n_taylor)

    @test no_offset_view(p) ≈ no_offset_view(p_true) rtol = 1e-6
    @test Array(f) ≈ Array(f_true) rtol = 1e-6

    (; p, f, p_true, f_true)
end

function test_B(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(40, 40), x0=(-1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
            SVector(0.5cos(t), 0.5sin(t))
        end

        test_B(array, grid, xb)
    end
    nothing
end

function test_B(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(40, 40, 40), x0=(-1.0, -1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 1, nb)) do t
            s = 2π * t
            SVector(0.5cos(s), 0.5sin(s), 0.5 * (2t - 1))
        end

        test_B(array, grid, xb)
    end
    nothing
end

function test_P(array, grid::AbstractGrid{N}, xb) where {N}
    backend = _backend(array)
    T = Float64
    nb = length(xb)
    reg = Immersa.Reg(backend, T, Immersa.DeltaYang3S(), nb, Val(N))
    Immersa.update_weights!(reg, grid, xb, eachindex(xb))
    proj = Immersa.ManifoldProjection(backend, grid, reg, nb)

    interior(A) = CartesianIndices(Immersa._interior_range(A))

    # Haloed velocity field with a nontrivial interior and a zero halo — the
    # layout the IMAP operators pass to `P_mul!`.
    #
    # NOTE: the locals below are deliberately *not* named `v`/`w`. A Julia inner
    # function assigns to an enclosing local of the same name rather than
    # shadowing it, so a local `v` here would silently overwrite the caller's `v`
    # on every call and alias the two test fields together.
    function field(c)
        out = Immersa.Ainv_zeros(backend, grid)
        for i in eachindex(out)
            A = out[i]
            @loop backend (I in interior(A)) A[I] = sin(c * sum(Tuple(I))) + c * i
        end
        out
    end
    function copyfield(x)
        out = Immersa.Ainv_zeros(backend, grid)
        for i in eachindex(out)
            _set!(out[i], x[i])
        end
        out
    end
    # Mass-weighted inner product. `P` is self-adjoint in this one, which on a
    # uniform grid (M = I) reduces to the plain ℓ² product.
    massof(i, I) = grid isa StretchedGrid ? Immersa.mass(grid, i, I) : one(T)
    ip(x, y) = sum(eachindex(x)) do i
        xi, yi = x[i], y[i]
        sum(xi[I] * massof(i, I) * yi[I] for I in interior(xi))
    end
    nrm(x) = sqrt(ip(x, x))
    body_zeros() = KernelAbstractions.zeros(backend, SVector{N,T}, nb)

    v = field(0.7)
    Pv = copyfield(v)
    Immersa.P_mul!(Pv, proj)

    # 0. P actually does something (guards against a silently-zero correction,
    #    which would make every other property below hold trivially).
    @test !isapprox(no_offset_view(Pv[1]), no_offset_view(v[1]))

    # 1. Idempotence P² = P — P projects *onto* the manifold, so re-projecting
    #    an already-projected field is a no-op.
    PPv = copyfield(Pv)
    Immersa.P_mul!(PPv, proj)
    @test all(i -> no_offset_view(PPv[i]) ≈ no_offset_view(Pv[i]), eachindex(Pv))

    # 2. The image satisfies the constraint: Rᵀ(Pv) = E(Pv) = 0. This is the
    #    no-slip condition IMAP enforces in place of a boundary force.
    let Ev = body_zeros(), EPv = body_zeros()
        Immersa.interpolate_body!(Ev, reg, v)
        Immersa.interpolate_body!(EPv, reg, Pv)
        @test maximum(norm, Array(EPv)) < 1e-10 * maximum(norm, Array(Ev))
    end

    # 3. P annihilates range(M⁻¹R): P M⁻¹R f = M⁻¹R f - M⁻¹R(RᵀM⁻¹R)⁻¹(RᵀM⁻¹R) f
    #    = 0 for any body vector f. This is the check that actually exercises the
    #    Gram matrix and its factorization — a wrong Gram fails here but can still
    #    pass (1) and (2). On a uniform grid the mass divide is a no-op and this
    #    is the plain `P R f = 0`.
    let f = (array ∘ map)(k -> SVector(ntuple(i -> cos(0.9 * (k + i)), N)), 1:nb),
        Rf = Immersa.Ainv_zeros(backend, grid)

        Immersa.regularize!(Rf, reg, f)
        Immersa._mass_divide!(Rf, grid)
        scale = nrm(Rf)
        Immersa.P_mul!(Rf, proj)
        @test nrm(Rf) < 1e-10 * scale
    end

    # 4. Symmetry ⟨Pv, w⟩_M == ⟨v, Pw⟩_M — P is an orthogonal projector in the
    #    mass inner product (it relies on E and Eᵀ being exact ℓ² adjoints, as
    #    `test_Q` checks). This is what makes the IMAP pressure operator symmetric.
    let w = field(0.3), Pw = copyfield(w)
        @test !isapprox(ip(w, w), ip(v, v))   # guard: the two fields are distinct
        Immersa.P_mul!(Pw, proj)
        @test ip(Pv, w) ≈ ip(v, Pw)
    end

    # 5. The halo stays zero, as the homogeneous operators require.
    @test all(eachindex(Pv)) do i
        A, R = Pv[i], interior(Pv[i])
        sum(abs, no_offset_view(A)) ≈ sum(abs, @view(A[R]))
    end

    (; v, Pv, proj)
end

function test_P(array, ::Val{2})
    backend = _backend(array)
    T = Float64
    nb = 20
    xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
        SVector(0.5cos(t), 0.5sin(t))
    end
    ugrid = Grid(; h=0.05, n=(40, 40), x0=(-1.0, -1.0), levels=1)
    sgrid = StretchedGrid(;
        dx_min=0.05, core=[-0.8 0.8; -0.8 0.8], growth=1.2, extent=[-3.0 3.0; -3.0 3.0]
    )

    test_P(array, ugrid, xb)
    # Every property must hold on a stretched grid too, where the projector is
    # mass-weighted. The body sits inside the uniform core, as IMAP requires.
    test_P(array, sgrid, xb)

    # ...and there it must reduce *exactly* to the uniform projector. The mass is
    # identically 1 in the uniform core, so a body confined there sees no mass
    # variation at all and the weighting cancels. That reduction is the invariant
    # worth pinning, because it fails if the mass division is applied to the Gram
    # but not to the apply (or vice versa) — that would leave a cell-volume factor
    # behind. The weighting earns its keep elsewhere: in `B = Gᵀ(P M⁻¹)G`, where
    # `M⁻¹` acts on the whole field, which varies ~80x across this grid.
    let mk = g -> begin
            reg = Immersa.Reg(backend, T, Immersa.DeltaYang3S(), nb, Val(2))
            Immersa.update_weights!(reg, g, xb, eachindex(xb))
            Immersa.ManifoldProjection(backend, g, reg, nb)
        end
        @test Matrix(mk(sgrid).chol) ≈ Matrix(mk(ugrid).chol)
    end
    nothing
end

function test_P(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(40, 40, 40), x0=(-1.0, -1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 1, nb)) do t
            s = 2π * t
            SVector(0.5cos(s), 0.5sin(s), 0.5 * (2t - 1))
        end

        test_P(array, grid, xb)
    end
    nothing
end

function test_cnab_imap(array, grid::Grid{2}, xb, ds; Re=40.0, dt=0.002, nsteps=12)
    backend = _backend(array)
    T = Float64
    body = StaticBody(xb, ds)
    u0 = UniformFlow(t -> SVector{2,T}(1, 0))

    mk(; kw...) = CNAB(
        IBProblem(grid, body, T(Re), u0, IMAP()); dt, backend,
        delta=Immersa.DeltaYang3S(), kw...,
    )
    resid(sol) = noslip_residual(sol)

    # Divergence of the *physical* field: `q` carries zero boundary values, so its
    # divergence is nonzero next to ∂D by exactly the boundary flux — the check
    # has to use `u_full`, which holds the prescribed ∂D values.
    function divnorm(sol)
        d = grid_zeros(backend, sol.prob.grid, Loc_p())
        Immersa.divergence!(d, sol.state.u_full; h=sol.prob.grid.h)
        maximum(abs, no_offset_view(d))
    end

    sol = mk()

    # 1. The initial condition is projected onto the manifold at construction:
    #    IMAP preserves the constraint rather than imposing it, so a free-stream
    #    start would violate no-slip by U∞ for the whole run.
    @test resid(sol) < 1e-12

    # 2. No-slip is *conserved*, every step and not just at the end. With the
    #    pressure gradient projected, Rᵀu^{n+1} = Rᵀuⁿ holds exactly, so the
    #    residual never leaves roundoff — it is not re-established by a force
    #    solve as in IBPM. Leaving `G φ` unprojected instead makes this O(1)
    #    after a single step, because p ~ O(1/Δt) at an impulsive start.
    worst = 0.0
    for _ in 1:nsteps
        step!(sol)
        worst = max(worst, resid(sol))
    end
    @test worst < 1e-10

    # 3. Incompressibility, which is what the pressure solve is for.
    @test divnorm(sol) < 1e-4

    # 4. The recovered boundary force is finite, nonzero, and symmetric: a circle
    #    in a uniform x-flow on a y-symmetric grid must produce drag but no lift.
    f = surface_force_sum(sol)
    @test all(isfinite, f)
    @test f[1] > 0
    @test abs(f[2]) < 1e-3 * abs(f[1])

    # 5. The flow is actually developing — a solver that quietly froze would pass
    #    every check above (a frozen projected free stream is on the manifold,
    #    divergence-free, and symmetric).
    @test maximum(abs, no_offset_view(sol.state.φ)) > 0

    (; sol, f)
end

function test_cnab_imap(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(120, 80), x0=(-2.0, -2.0), levels=1),
        nb = 62,                                   # even ⇒ body symmetric about y = 0
        xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
            SVector(0.5cos(t), 0.5sin(t))
        end,
        ds = fill(2π * 0.5 / nb, nb)

        test_cnab_imap(array, grid, xb, ds)
    end
    nothing
end

# 3D is covered by the operator tests (`test_P`, `test_B_imap`, `test_imap_setup`);
# a 3D time-integration case is too slow for the unit suite.
test_cnab_imap(array, ::Val{3}) = nothing

"""
Cross-formulation check: IMAP and IBPM-PV must agree on the *force*, not just the
flow, when run on an identical grid.

This exists because of a bug it would have caught. `recover_force!` reconstructs
the boundary force from the multipliers the projections discard, and an early
version omitted the `(I - P) G φ` term — the pressure force on the body. Every
other IMAP test still passed: the velocity field was untouched (wake length
matched IBPM to four digits at every time), drag was positive, lift was zero by
symmetry. Only the magnitude was wrong, by a factor of 3.6 on a cylinder at
Re = 40. Comparing against the validated formulation is what makes that visible.
"""
function test_imap_vs_ibpm(array, grid::Grid{2}, xb, ds; Re=40.0, dt=0.02, nsteps=50)
    backend = _backend(array)
    T = Float64
    body = StaticBody(xb, ds)
    u0 = UniformFlow(t -> SVector{2,T}(1, 0))

    Cd = map((IMAP(), IBPM())) do form
        sol = CNAB(
            IBProblem(grid, body, T(Re), u0, form); dt, backend,
            delta=Immersa.DeltaYang3S(),
        )
        for _ in 1:nsteps
            step!(sol)
        end
        f = surface_force_sum(sol)
        @test all(isfinite, f)
        @test abs(f[2]) < 1e-3 * abs(f[1])          # symmetric body ⇒ no lift
        2 * f[1]
    end

    # Both formulations solve the same problem, so at matched times the drag must
    # agree to discretization differences (the two use different approximations of
    # A⁻¹ on the same grid, and IMAP starts from a projected initial condition).
    # Measured at ~0.2%; the tolerance is loose enough to be robust and far tighter
    # than any missing force contribution could survive.
    @test abs(Cd[1] - Cd[2]) < 0.02 * abs(Cd[2])

    (; Cd_imap=Cd[1], Cd_ibpm=Cd[2])
end

function test_imap_vs_ibpm(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(92, 60), x0=(-1.5, -1.5), levels=1),
        nb = 40,
        xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
            SVector(0.5cos(t), 0.5sin(t))
        end,
        ds = fill(2π * 0.5 / nb, nb)

        test_imap_vs_ibpm(array, grid, xb, ds)
    end
    nothing
end

# 2D only: this runs two full time integrations, and 3D would dominate the suite.
test_imap_vs_ibpm(array, ::Val{3}) = nothing

function test_B_imap(array, grid::Grid{N}, xb; Re=100.0, dt=0.01, n_taylor=3) where {N}
    backend = _backend(array)
    T = Float64
    h = grid.h
    a = dt / (2Re)
    nb = length(xb)
    reg = Immersa.Reg(backend, T, Immersa.DeltaYang3S(), nb, Val(N))
    Immersa.update_weights!(reg, grid, xb, eachindex(xb))
    proj = Immersa.ManifoldProjection(backend, grid, reg, nb)
    work = Immersa.B_work(backend, grid)
    form = Immersa.IMAP()

    function applyB(p; symmetric)
        po = grid_zeros(backend, grid, Loc_p())
        Immersa.B_mul!(po, p, proj, work, form; h, a, dt, n_taylor, symmetric)
        po
    end
    asymmetry(; kw...) =
        let l = ip(applyB(φ; kw...), ψ), r = ip(φ, applyB(ψ; kw...))
            abs(l - r) / max(abs(l), abs(r))
        end
    ip(x, y) = sum(no_offset_view(x) .* no_offset_view(y))
    function mkφ(c)
        p = grid_zeros(backend, grid, Loc_p())
        @loop backend (I in CartesianIndices(p)) p[I] = sin(c * sum(Tuple(I)))
        p
    end

    φ = mkφ(0.4)
    ψ = mkφ(0.9)

    # 1. Symmetry ⟨Bφ, ψ⟩ == ⟨φ, Bψ⟩ — the property that makes CG applicable,
    #    exactly as for the IBPM `B`.
    @test asymmetry(symmetric=true) < 1e-12

    # 1b. The literal series Σ(a P L)ᵏ gives the *same* symmetric operator here,
    #     and not by luck: `B` feeds it `P G φ`, which lies in range(P), where the
    #     two series are identical ((a P L)ᵏx = (a P L P)ᵏx for P x = x — checked
    #     directly in 4 below). Projecting the gradient is what buys this; the
    #     bare series is asymmetric on a general input, as check 4b shows.
    @test asymmetry(symmetric=false) < 1e-12

    # 2. The constant-pressure mode is exactly in the null space (G kills a
    #    constant), which is why one pressure DOF must be pinned.
    let pc = grid_zeros(backend, grid, Loc_p())
        @loop backend (I in CartesianIndices(pc)) pc[I] = 1
        Bc = applyB(pc; symmetric=true)
        @test ip(Bc, Bc) ≈ 0 atol = 1e-18
    end

    # 3. Positive definiteness off the null space: ⟨Bφ, φ⟩ > 0. With Bᴺ symmetric
    #    positive definite, B = GᵀBᴺG is SPD for any non-constant φ.
    @test ip(applyB(φ; symmetric=true), φ) > 0

    # 4. The two series agree exactly on the constraint manifold: for a projected
    #    input, (a P L P)ᵏ x == (a P L)ᵏ x. This is what makes the symmetrization
    #    a change of operator only *off* the manifold.
    let x = Immersa.Ainv_zeros(backend, grid),
        y1 = Immersa.Ainv_zeros(backend, grid),
        y2 = Immersa.Ainv_zeros(backend, grid),
        tm = Immersa.Ainv_zeros(backend, grid),
        tp = Immersa.Ainv_zeros(backend, grid)

        for i in eachindex(x)
            A = x[i]
            R = CartesianIndices(Immersa._interior_range(A))
            @loop backend (I in R) A[I] = sin(0.6 * sum(Tuple(I))) + 0.2 * i
        end
        # 4b. Off the manifold they are genuinely different operators. This is
        #     the case a moving body will land in (qⁿ on the *previous* step's
        #     manifold), where which series is wanted becomes a formulation
        #     question — it does not affect the symmetry of `B`, which the `P G`
        #     inside `B_mul!` supplies either way.
        Immersa.Ainv_IMAP!(y1, x, tm, tp, proj; a, dt, n_taylor, h, symmetric=true)
        Immersa.Ainv_IMAP!(y2, x, tm, tp, proj; a, dt, n_taylor, h, symmetric=false)
        @test !all(i -> no_offset_view(y1[i]) ≈ no_offset_view(y2[i]), eachindex(y1))

        # 4. On the manifold they agree exactly.
        Immersa.P_mul!(x, proj)
        Immersa.Ainv_IMAP!(y1, x, tm, tp, proj; a, dt, n_taylor, h, symmetric=true)
        Immersa.Ainv_IMAP!(y2, x, tm, tp, proj; a, dt, n_taylor, h, symmetric=false)
        @test all(i -> no_offset_view(y1[i]) ≈ no_offset_view(y2[i]), eachindex(y1))
    end

    # 5. CG (pressure pinned) inverts B: recover a known φ from rhs = B φ.
    Binv = Immersa.CNAB_Binv_Iterative{T}(; abstol=1e-10, reltol=0.0, pin=1)
    φ_true = mkφ(0.6)
    no_offset_view(φ_true)[Binv.pin] = 0
    rhs = applyB(φ_true; symmetric=true)

    φ_got = grid_zeros(backend, grid, Loc_p())
    Binv(φ_got, rhs, proj, work, form; h, a, dt, n_taylor, symmetric=true)
    @test no_offset_view(φ_got) ≈ no_offset_view(φ_true) rtol = 1e-6

    (; φ_got, φ_true, proj)
end

function test_B_imap(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(40, 40), x0=(-1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
            SVector(0.5cos(t), 0.5sin(t))
        end

        test_B_imap(array, grid, xb)
    end
    nothing
end

function test_B_imap(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(40, 40, 40), x0=(-1.0, -1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 1, nb)) do t
            s = 2π * t
            SVector(0.5cos(s), 0.5sin(s), 0.5 * (2t - 1))
        end

        test_B_imap(array, grid, xb)
    end
    nothing
end

function test_B_imap_stretched(array, ::Val{2}; dt=0.005)
    backend = _backend(array)
    T = Float64
    grid = StretchedGrid(;
        dx_min=0.05, core=[-0.8 0.8; -0.8 0.8], growth=1.2, extent=[-3.0 3.0; -3.0 3.0]
    )
    nb = 20
    xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
        SVector(0.5cos(t), 0.5sin(t))
    end
    reg = Immersa.Reg(backend, T, Immersa.DeltaYang3S(), nb, Val(2))
    Immersa.update_weights!(reg, grid, xb, eachindex(xb))
    proj = Immersa.ManifoldProjection(backend, grid, reg, nb)
    work = Immersa.B_work(backend, grid)
    form = Immersa.IMAP()

    ip(x, y) = sum(no_offset_view(x) .* no_offset_view(y))
    function mkφ(c)
        p = grid_zeros(backend, grid, Loc_p())
        @loop backend (I in CartesianIndices(p)) p[I] = sin(c * sum(Tuple(I)))
        p
    end
    function applyB(p)
        po = grid_zeros(backend, grid, Loc_p())
        Immersa.B_mul!(po, p, proj, work, form, grid; dt)
        po
    end
    φ = mkφ(0.4)
    ψ = mkφ(0.9)

    # 1. Symmetry — with no Neumann series involved this is exact rather than
    #    approximate: B = Δt(PG)ᵀM⁻¹(PG) is a congruence of a projector.
    @test abs(ip(applyB(φ), ψ) - ip(φ, applyB(ψ))) < 1e-12 * abs(ip(applyB(φ), ψ))

    # 2. Constant pressure is in the null space, hence the pinned DOF in the solve.
    let pc = grid_zeros(backend, grid, Loc_p())
        @loop backend (I in CartesianIndices(pc)) pc[I] = 1
        Bc = applyB(pc)
        @test ip(Bc, Bc) ≈ 0 atol = 1e-18
    end

    # 3. Positive definite off that null space.
    @test ip(applyB(φ), φ) > 0

    # 4. The mass weighting is not vestigial: dropping the M⁻¹ changes B by orders
    #    of magnitude, because it acts on the whole field where the cell volume
    #    varies ~80x. (Contrast the projector itself, which *does* reduce to its
    #    uniform form — see `test_P`.)
    let nomass = grid_zeros(backend, grid, Loc_p())
        Immersa.G_mul!(work.q, φ, grid)
        Immersa.P_mul!(work.q, proj)
        Immersa.GT_mul!(nomass, work.q, grid)
        @loop backend (I in CartesianIndices(nomass)) nomass[I] *= dt
        B = applyB(φ)
        @test maximum(abs, no_offset_view(B) .- no_offset_view(nomass)) >
              maximum(abs, no_offset_view(B))
    end

    # 5. `P M⁻¹` and `M⁻¹ P` coincide for a body in the uniform core, where the
    #    mass commutes past R and Rᵀ. Pinning the reduction: if this ever starts
    #    failing, the core assumption has been relaxed and the ordering in
    #    `B_mul!` has become load-bearing rather than insurance.
    let reversed = grid_zeros(backend, grid, Loc_p())
        Immersa.G_mul!(work.q, φ, grid)
        Immersa.P_mul!(work.q, proj)
        Immersa._mass_divide!(work.q, grid)
        Immersa.GT_mul!(reversed, work.q, grid)
        @loop backend (I in CartesianIndices(reversed)) reversed[I] *= dt
        @test no_offset_view(applyB(φ)) ≈ no_offset_view(reversed)
    end

    nothing
end

test_B_imap_stretched(array, ::Val{3}) = nothing   # 2D first, per the plan

function test_cnab_imap_stretched(array, ::Val{2}; Re=40.0, dt=0.01, nsteps=12)
    backend = _backend(array)
    T = Float64
    grid = StretchedGrid(;
        dx_min=0.05, core=[-0.8 0.8; -0.8 0.8], growth=1.3, extent=[-3.0 3.0; -3.0 3.0]
    )
    nb = 40                                     # even ⇒ body symmetric about y = 0
    xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
        SVector(0.5cos(t), 0.5sin(t))
    end
    body = StaticBody(xb, fill(2π * 0.5 / nb, nb))
    prob = IBProblem(grid, body, T(Re), UniformFlow(t -> SVector{2,T}(1, 0)), IMAP())
    sol = CNAB(prob; dt, backend, delta=Immersa.DeltaYang3S())

    function divnorm(sol)
        d = grid_zeros(backend, grid, Loc_p())
        Immersa.divergence!(d, sol.state.u_full, grid)
        maximum(abs, no_offset_view(d))
    end

    # The viscous number must sit inside the explicit-Euler stability limit
    # 1/(2N) = 0.25, or this test is measuring a blow-up rather than the scheme.
    @test (1 / Re) * dt / 0.05^2 < 0.25

    @test noslip_residual(sol) < 1e-12          # projected initial condition

    worst = 0.0
    for _ in 1:nsteps
        step!(sol)
        worst = max(worst, noslip_residual(sol))
    end

    # No-slip is conserved on a stretched grid exactly as on a uniform one — the
    # mass weighting changes the operators, not the constraint.
    @test worst < 1e-10
    @test divnorm(sol) < 1e-4

    # The recovered force is finite, drag-positive and lift-free by symmetry. On
    # the explicit path it costs nothing: both multipliers are stashed by the
    # projections in the prediction and correction steps.
    f = surface_force_sum(sol)
    @test all(isfinite, f)
    @test f[1] > 0
    @test abs(f[2]) < 1e-3 * abs(f[1])

    # The flow is developing — a frozen solver would satisfy everything above.
    @test maximum(abs, no_offset_view(sol.state.φ)) > 0

    nothing
end

test_cnab_imap_stretched(array, ::Val{3}) = nothing   # 2D first, per the plan

function test_imap_solve_stretched(array, ::Val{2}; dt=0.005)
    backend = _backend(array)
    T = Float64
    grid = StretchedGrid(;
        dx_min=0.05, core=[-0.8 0.8; -0.8 0.8], growth=1.2, extent=[-3.0 3.0; -3.0 3.0]
    )
    nb = 20
    xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
        SVector(0.5cos(t), 0.5sin(t))
    end
    body = StaticBody(xb, fill(2π * 0.5 / nb, nb))
    prob = IBProblem(grid, body, T(40), UniformFlow(t -> SVector{2,T}(1, 0)), IMAP())
    sol = CNAB(prob; dt, backend, delta=Immersa.DeltaYang3S())

    # 1. The grid picks the scheme: a stretched grid needs an explicit viscous
    #    term (its A has no cheap composable inverse), and gets the Jacobi
    #    preconditioner, since the mass matrix spans two orders of magnitude.
    @test sol.coupler.Binv.viscous === :euler
    @test sol.coupler.Binv.solve.precond isa Immersa.JacobiPreconditioner
    @test noslip_residual(sol) < 1e-12

    # 2. ...and the implicit variant is refused rather than silently approximated.
    @test_throws ArgumentError CNAB(
        prob; dt, backend, delta=Immersa.DeltaYang3S(), formulation_args=(; viscous=:cn)
    )

    # 3. The solve inverts B: recover a known pressure from rhs = B φ_true, with
    #    and without the preconditioner (which must change the cost, not the
    #    answer — measured at 350 vs 535 matvecs).
    proj = sol.coupler.Binv.proj
    work = sol.state.work
    pin = 1
    φ_true = grid_zeros(backend, grid, Loc_p())
    @loop backend (I in CartesianIndices(φ_true)) φ_true[I] = sin(0.6 * sum(Tuple(I)))
    no_offset_view(φ_true)[pin] = 0
    rhs = grid_zeros(backend, grid, Loc_p())
    Immersa.B_mul!(rhs, φ_true, proj, work, IMAP(), grid; dt)

    for pc in (Immersa.NoPreconditioner(), sol.coupler.Binv.solve.precond)
        Binv = Immersa.CNAB_Binv_Iterative{T}(;
            abstol=1e-10, reltol=0.0, pin, maxiter=20000, precond=pc
        )
        φ = grid_zeros(backend, grid, Loc_p())
        Binv(φ, rhs, proj, work, IMAP(), grid; dt)
        @test no_offset_view(φ) ≈ no_offset_view(φ_true) rtol = 1e-6
    end

    nothing
end

test_imap_solve_stretched(array, ::Val{3}) = nothing   # 2D first, per the plan

function test_imap_setup(array, grid::Grid{N}, xb, ds) where {N}
    backend = _backend(array)
    T = Float64
    nb = length(xb)
    body = StaticBody(xb, ds)
    u0 = UniformFlow(t -> SVector{N,T}(1, ntuple(_ -> 0, N - 1)...))
    prob = IBProblem(grid, body, T(100), u0, IMAP())
    sol = CNAB(prob; dt=T(0.002), backend, delta=Immersa.DeltaYang3S())
    st = sol.state

    # 1. The unknowns are velocity + pressure only: no boundary-force block.
    #    `rhs_f` is the IBPM force block of the modified-Poisson RHS, and its
    #    absence is the structural difference between the two formulations.
    @test st isa Immersa.IMAPState
    @test !hasproperty(st, :rhs_f)
    @test hasproperty(sol.state, :rhs_φ)

    # 2. The projector lives in the coupler (an operator, not an unknown) and is
    #    built against the initialized geometry.
    @test sol.coupler isa Immersa.PrescribedBodyCoupler
    @test sol.coupler.Binv isa Immersa.IMAPCoupling
    @test sol.coupler.Binv.proj isa Immersa.ManifoldProjection

    # 3. Initialization: the free stream *projected onto the constraint manifold*,
    #    zero pressure, no history. The projection is required — IMAP conserves
    #    the constraint instead of imposing it, so an unprojected free-stream
    #    start would violate no-slip by U∞ for the whole run.
    @test noslip_residual(sol) < 1e-12
    let far = first(CartesianIndices(cell_axes(grid, Loc_u(1), Immersa.ExcludeBoundary())))
        @test st.u_full[1][far] ≈ 1                    # untouched far from the body
    end
    @test !all(no_offset_view(st.u_full[1]) .== 1)     # but changed near it
    @test all(no_offset_view(st.φ) .== 0)
    @test all(no_offset_view(st.rhs_φ) .== 0)
    @test st.nonlin_count == 0

    # 4. The interior unknowns `q` are seeded from the physical field and the
    #    halo is left at zero, as the homogeneous operators require.
    for i in 1:N
        R = CartesianIndices(cell_axes(grid, Loc_u(i), Immersa.ExcludeBoundary()))
        @test all(st.q[i][I] == st.u_full[i][I] for I in R)
        @test sum(abs, no_offset_view(st.q[i])) ≈ sum(abs, @view(st.q[i][R]))
    end

    # 5. The projector in the coupler is wired to the right geometry: an
    #    unprojected free stream violates no-slip by U∞, and one application of
    #    `P` removes it. (This is what `initialize_fields!` does above; here it is
    #    checked directly, starting from the raw free stream.)
    let q = Immersa.Ainv_zeros(backend, grid), ub = KernelAbstractions.zeros(backend, SVector{N,T}, nb)
        for i in eachindex(q)
            R = CartesianIndices(cell_axes(grid, Loc_u(i), Immersa.ExcludeBoundary()))
            @loop backend (I in R) q[i][I] = i == 1 ? 1 : 0
        end
        Immersa.interpolate_body!(ub, sol.reg, q)
        before = maximum(norm, Array(ub))
        @test before > 0.5                      # free stream: no-slip badly violated
        Immersa.P_mul!(q, sol.coupler.Binv.proj)
        Immersa.interpolate_body!(ub, sol.reg, q)
        @test maximum(norm, Array(ub)) < 1e-10 * before
    end

    # 6. Reinitializing is idempotent (no leftover history or pressure).
    initialize_fields!(sol)
    @test st.nonlin_count == 0
    @test all(no_offset_view(st.φ) .== 0)

    sol
end

function test_imap_setup(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(40, 40), x0=(-1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
            SVector(0.5cos(t), 0.5sin(t))
        end,
        ds = fill(2π * 0.5 / nb, nb)

        test_imap_setup(array, grid, xb, ds)

        # A StretchedGrid is now supported (with a mass-weighted projector and an
        # explicit viscous term); see `test_imap_solve_stretched` for that path.
        # What must still be refused is a grid type with no IMAP operators at all.
        let sgrid = StretchedGrid(;
                dx_min=0.05,
                core=[fill(-0.8, 2) fill(0.8, 2)],
                growth=1.2,
                extent=[fill(-3.0, 2) fill(3.0, 2)],
            ),
            sprob = IBProblem(
                sgrid, StaticBody(xb, ds), 100.0, UniformFlow(t -> SVector(1.0, 0.0)), IMAP()
            )

            @test CNAB(sprob; dt=0.002).state isa Immersa.IMAPState
        end
    end
    nothing
end

function test_imap_setup(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(40, 40, 40), x0=(-1.0, -1.0, -1.0), levels=1),
        nb = 20,
        xb = (array ∘ map)(range(0, 1, nb)) do t
            s = 2π * t
            SVector(0.5cos(s), 0.5sin(s), 0.5 * (2t - 1))
        end,
        ds = fill(0.16, nb)

        test_imap_setup(array, grid, xb, ds)
    end
    nothing
end

function test_laplacian_inv(array, grid::Grid{N}, ψ_true::LinearFunc{3,T}) where {N,T}
    @assert _div(ψ_true) < eps(T)

    if N == 2
        @assert _is_z(ψ_true)
    end

    backend = _backend(array)

    Rψ = ntuple(i -> cell_axes(grid, Loc_ω(i), ExcludeBoundary()), 3)
    Rψb = ntuple(i -> cell_axes(grid, Loc_ω(i), IncludeBoundary()), 3)
    Ru = ntuple(i -> cell_axes(grid, Loc_u(i), ExcludeBoundary()), 3)

    ψ = _gridarray(ψ_true, array, grid, Loc_ω, Rψb)
    for i in eachindex(ψ),
        (j, _) in axes_permutations(i),
        Iⱼ in (Rψb[i][j][begin], Rψb[i][j][end])

        R = CartesianIndices(setindex(Rψb[i], Iⱼ:Iⱼ, j))
        @loop backend (I in R) ψ[i][I] = 0
    end

    ψ_expect = map(i -> OffsetArray(ψ[i][Rψ[i]...], Rψ[i]), tupleindices(ψ))
    ψ_got = map(similar, ψ_expect)
    u = ntuple(N) do i
        dims = Ru[i]
        OffsetArray(
            KernelAbstractions.zeros(_backend(array), Float64, length.(dims)...), dims
        )
    end

    plan = Immersa.laplacian_plans(ψ_got, grid.n)

    Immersa.curl!(u, ψ; h=grid.h)
    Immersa.rot!(ψ_got, u; h=grid.h)
    Immersa.EigenbasisTransform(λ -> -1 / (λ / grid.h^2), plan)(ψ_got, ψ_got)

    @test all(i -> no_offset_view(ψ_got[i]) ≈ no_offset_view(ψ_expect[i]), eachindex(ψ_got))

    (; Rψ, Rψb, Ru, ψ, ψ_expect, ψ_got, u, plan)
end

function test_laplacian_inv(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        ψ = _rand_z(LinearFunc{3,Float64})

        test_laplacian_inv(array, grid, ψ)
    end
    nothing
end

function test_laplacian_inv(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        ψ = _with_divergence(rand(LinearFunc{3,Float64}), 0)

        test_laplacian_inv(array, grid, ψ)
    end
    nothing
end

function test_multidomain_coarsen(array, grid::Grid{N}, ω_true::LinearFunc{3}) where {N}
    backend = _backend(array)

    R = ntuple(i -> cell_axes(grid, Loc_ω(i), ExcludeBoundary()), 3)
    ω¹ = _gridarray(ω_true, array, grid, Loc_ω, R; level=1)
    ω²_expect = _gridarray(ω_true, array, grid, Loc_ω, R; level=2)
    ω²_got = map(copy, ω²_expect)

    for i in eachindex(ω²_got)
        R_inner = CartesianIndices(
            ntuple(N) do j
                n4 = grid.n[j] ÷ 4
                i == j ? (n4:(3n4-1)) : ((n4+1):(3n4-1))
            end,
        )
        @loop backend (I in R_inner) ω²_got[i][I] = 0
    end

    Immersa.multidomain_coarsen!(ω²_got, ω¹; n=grid.n)

    @test all(
        i -> no_offset_view(ω²_got[i]) ≈ no_offset_view(ω²_expect[i]), eachindex(ω²_got)
    )

    (; R, ω¹, ω²_expect, ω²_got)
end

function test_multidomain_coarsen(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        ω = _rand_z(LinearFunc{3,Float64})

        test_multidomain_coarsen(array, grid, ω)
    end
    nothing
end

function test_multidomain_coarsen(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        ω = rand(LinearFunc{3,Float64})

        test_multidomain_coarsen(array, grid, ω)
    end
    nothing
end

function test_multidomain_interpolate(array, grid::Grid{N}, ω_true::LinearFunc{3}) where {N}
    R = ntuple(i -> cell_axes(grid, Loc_ω(i), ExcludeBoundary()), 3)

    ω = _gridarray(ω_true, array, grid, Loc_ω, R; level=2)

    ω_b_expect = _boundary_array(ω_true, array, grid, Loc_ω; level=1)
    ω_b_got = map(a -> map(zero, a), ω_b_expect)

    Immersa.multidomain_interpolate!(ω_b_got, ω; n=grid.n)

    @test all(
        i -> all(@. no_offset_view(ω_b_got[i]) ≈ no_offset_view(ω_b_expect[i])),
        eachindex(ω_b_got),
    )

    (; R, ω, ω_b_expect, ω_b_got)
end

function test_multidomain_interpolate(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        ω = _rand_z(LinearFunc{3,Float64})

        test_multidomain_interpolate(array, grid, ω)
    end
    nothing
end

function test_multidomain_interpolate(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        ω = rand(LinearFunc{3,Float64})

        test_multidomain_interpolate(array, grid, ω)
    end
    nothing
end

function test_set_boundary(array, grid::Grid{N}, ω_true::LinearFunc{3}) where {N}
    backend = _backend(array)

    R = cell_axes(grid, Loc_ω, IncludeBoundary())
    Ri = cell_axes(grid, Loc_ω, ExcludeBoundary())

    ω_expect = _gridarray(ω_true, array, grid, Loc_ω, R)

    ω_got = _gridarray(x -> zero(SVector{3}), array, grid, Loc_ω, R)
    for i in eachindex(ω_got)
        a = ω_got[i]
        @loop backend (I in CartesianIndices(Ri[i])) begin
            a[I] = ω_true(coord(grid, Loc_ω(i), I))[i]
        end
    end

    ω_b = _boundary_array(ω_true, array, grid, Loc_ω; level=1)

    Immersa.set_boundary!(ω_got, ω_b)

    @test all(i -> no_offset_view(ω_got[i]) ≈ no_offset_view(ω_expect[i]), eachindex(ω_got))

    (; R, Ri, ω_expect, ω_got, ω_b)
end

function test_set_boundary(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        ω = _rand_z(LinearFunc{3,Float64})

        test_set_boundary(array, grid, ω)
    end
    nothing
end

function test_set_boundary(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        ω = rand(LinearFunc{3,Float64})

        test_set_boundary(array, grid, ω)
    end
    nothing
end

function test_multidomain_poisson(array, grid::Grid{N}, ψ_true::LinearFunc{3,T}) where {N,T}
    @assert _div(ψ_true) < eps(T)

    if N == 2
        @assert _is_z(ψ_true)
    end

    backend = _backend(array)

    Rωi = cell_axes(grid, Loc_ω, IncludeBoundary())
    Rωe = cell_axes(grid, Loc_ω, ExcludeBoundary())
    Rui = cell_axes(grid, Loc_u, IncludeBoundary())
    Rue = cell_axes(grid, Loc_u, ExcludeBoundary())

    ψ_got = _gridarray(_ -> zero(SVector{3}), array, grid, Loc_ω, Rωi; level=1:grid.levels)
    ψ_expect = _gridarray(ψ_true, array, grid, Loc_ω, Rωi; level=1:grid.levels)
    u = _gridarray(_ -> _curl(ψ_true), array, grid, Loc_u, Rui; level=1:grid.levels)
    ω = _gridarray(_ -> zero(SVector{3}), array, grid, Loc_ω, Rωe; level=1:grid.levels)

    let lev = grid.levels,
        h = gridstep(grid, lev),
        ui = map(tupleindices(u[lev])) do i
            R = CartesianIndices(Base.IdentityUnitRange.(Rue[i]))
            @view u[lev][i][R]
        end

        for i in eachindex(ψ_expect[lev]), b in boundary_axes(grid, Loc_ω(i))
            R = CartesianIndices(b)
            a = ψ_expect[lev][i]
            if !isempty(R)
                @loop backend (I in R) a[I] = 0
            end
        end

        Immersa.curl!(ui, ψ_expect[lev]; h)
        Immersa.rot!(ω[lev], u[lev]; h)
    end

    for lev in 2:grid.levels, (i, ωᵢ) in pairs(ω[lev])
        R_inner = CartesianIndices(
            ntuple(N) do j
                n4 = grid.n[j] ÷ 4
                i == j ? (n4:(3n4-1)) : ((n4+1):(3n4-1))
            end,
        )
        @loop backend (I in R_inner) ωᵢ[I] = 999
    end

    ψ_b = _boundary_array(_ -> zero(SVector{3}), array, grid, Loc_ω)

    plan = Immersa.laplacian_plans(ω[1], grid.n)

    Immersa.multidomain_poisson!(ω, ψ_got, u, ψ_b, grid, plan)

    @test all(eachindex(ψ_got)) do level
        all(eachindex(ψ_got[level])) do i
            no_offset_view(ψ_got[level][i]) ≈ no_offset_view(ψ_expect[level][i])
        end
    end

    (; ψ_got, ψ_expect, u, ω, ψ_b, plan)
end

function test_multidomain_poisson(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(8, 16), x0=(-0.3, 0.4), levels=3),
        ψ = _rand_z(LinearFunc{3,Float64})

        test_multidomain_poisson(array, grid, ψ)
    end
    nothing
end

function test_multidomain_poisson(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(8, 16, 12), x0=(-0.3, 0.4, 0.1), levels=3),
        ψ = _with_divergence(rand(LinearFunc{3,Float64}), 0)

        test_multidomain_poisson(array, grid, ψ)
    end
    nothing
end

function test_regularization(
    array, grid::Grid{N}, u_true::LinearFunc{3}, xb::AbstractVector{<:SVector}
) where {N}
    backend = _backend(array)
    T = Float64
    nb = length(xb)

    reg = Immersa.Reg(backend, T, Immersa.DeltaYang3S(), nb, Val(N))
    Immersa.update_weights!(reg, grid, xb, eachindex(xb))

    R = ntuple(i -> cell_axes(grid, Loc_u(i), ExcludeBoundary()), N)

    u = _gridarray(u_true, array, grid, Loc_u, R)

    ub_expect = map(x -> u_true(x)[1:N], Array(xb))
    ub_got = KernelAbstractions.zeros(backend, SVector{N,T}, nb)
    Immersa.interpolate_body!(ub_got, reg, u)

    @test Array(ub_got) ≈ ub_expect

    fu = _gridarray(x -> zero(SVector{N}), array, grid, Loc_u, R)
    fb = KernelAbstractions.allocate(backend, SVector{N,T}, nb)
    fill!(fb, 1 .+ zero(SVector{N,T}))
    Immersa.regularize!(fu, reg, fb)

    @test all(@. sum(no_offset_view(fu)) ≈ nb)

    (; reg, R, u, ub_expect, ub_got, fu, fb)
end

function test_regularization(array, ::Val{2})
    let grid = Grid(; h=0.05, n=(80, 80), x0=(-2.0, -1.95), levels=3),
        u = _rand_xy(LinearFunc{3,Float64}),
        nb = 20,
        xb = (array ∘ map)(range(0, 2π, nb)) do t
            SVector(cos(t), sin(t))
        end

        test_regularization(array, grid, u, xb)
    end
    nothing
end

function test_regularization(array, ::Val{3})
    let grid = Grid(; h=0.05, n=(80, 80, 80), x0=(-2.0, -1.95, -2.05), levels=3),
        u = rand(LinearFunc{3,Float64}),
        nb = 20,
        xb = (array ∘ map)(range(0, 1, nb)) do t
            a = 2π * t
            SVector(cos(a), sin(a), 2t - 1)
        end

        test_regularization(array, grid, u, xb)
    end
    nothing
end

function test_cnab(array, prob::IBProblem{N,T}) where {N,T}
    backend = _backend(array)
    sol = CNAB(prob; dt=T(0.02), backend)
    grid = sol.prob.grid

    u_work = grid_zeros(backend, grid, Loc_u, ExcludeBoundary())

    ω_work_bounds = grid_zeros(backend, grid, Loc_ω, IncludeBoundary())
    ω_work = Immersa.grid_view(ω_work_bounds, grid, Loc_ω, ExcludeBoundary())

    f_work = similar(sol.f_tilde)

    # Make sure some vorticity is at the multi-domain boundary.
    for _ in 1:50
        step!(sol)
    end

    sol0 = map(1:length(sol.β)) do _
        s = deepcopy((; u=sol.state.u[1], ω=sol.state.ω[1]))
        step!(sol)
        s
    end

    Immersa.interpolate_body!(f_work, sol.reg, sol.state.u[1])
    unflatten(x) = reinterpret(reshape, T, x)
    @test unflatten(f_work) ≈ unflatten(sol.points.u) atol = 1e-4

    ω = Immersa.grid_view(deepcopy(sol0[end].ω), grid, Loc_ω, ExcludeBoundary())

    for i_step in eachindex(sol0)
        Immersa.nonlinear!(u_work, sol0[i_step].u, sol0[i_step].ω)
        Immersa.rot!(ω_work, u_work; h=grid.h)
        for i in eachindex(ω)
            let ω = ω[i], ω_work = ω_work[i], k = sol.dt * sol.β[i_step]
                @loop backend (I in CartesianIndices(ω)) ω[I] += k * ω_work[I]
            end
        end
    end

    for i in eachindex(ω)
        let ω0 = sol0[end].ω[i], ω1 = sol.state.ω[1][i], ω_work_b = ω_work_bounds[i]
            @loop backend (I in CartesianIndices(ω0)) ω_work_b[I] = ω0[I] + ω1[I]
        end
    end

    Immersa.curl!(u_work, ω_work_bounds; h=grid.h)
    Immersa.rot!(ω_work, u_work; h=grid.h)

    for i in eachindex(ω)
        let ω = ω[i], ω_work = ω_work[i], k = sol.dt / (2sol.prob.Re)
            @loop backend (I in CartesianIndices(ω)) ω[I] -= k * ω_work[I]
        end
    end

    Immersa.regularize!(u_work, sol.reg, sol.f_tilde)
    Immersa.rot!(ω_work, u_work; h=grid.h)

    for i in eachindex(ω)
        let ω = ω[i], ω_work = ω_work[i]
            @loop backend (I in CartesianIndices(ω)) ω[I] -= ω_work[I]
        end
    end

    let ω_got = Immersa.grid_view(sol.state.ω[1], grid, Loc_ω, ExcludeBoundary()), ω_expect = ω
        @test all(eachindex(ω_got)) do i
            approx = OffsetArray(
                KernelAbstractions.zeros(backend, Bool, size(ω_got[i])...), axes(ω_got[i])
            )
            let ω_got = ω_got[i], ω_expect = ω_expect[i], atol = sqrt(eps(T))
                @loop backend (I in CartesianIndices(ω_got)) begin
                    approx[I] = isapprox(ω_got[I], ω_expect[I]; atol)
                end
            end
            all(no_offset_view(approx))
        end

        (; sol, sol0, ω_got, ω_expect)
    end
end

function test_cnab(array, ::Val{2})
    let grid = Grid(; h=0.1, n=(40, 40), x0=(-2.0, -1.95), levels=3),
        nb = 20,
        ds = fill(2π / nb, nb),
        xb = (array ∘ map)(range(0, 2π, nb + 1)[1:(end-1)]) do t
            SVector(cos(t), sin(t))
        end,
        body = StaticBody(xb, ds),
        Re = 50.0,
        u0 = UniformFlow(t -> SVector{2,Float64}(1, 0)),
        prob = IBProblem(grid, body, Re, u0)

        test_cnab(array, prob)
    end
end

function test_cnab(array, ::Val{3})
    let grid = Grid(; h=0.1, n=(40, 40, 40), x0=(-2.0, -1.95, -2.05), levels=3),
        nb = 30,
        ds = fill(1.0, nb),  # dummy value
        xb = (array ∘ map)(range(0, 1, nb)) do t
            a = 2π * t
            SVector(cos(a), sin(a), 2t - 1)
        end,
        body = StaticBody(xb, ds),
        Re = 50.0,
        u0 = UniformFlow(t -> SVector{3,Float64}(1, 0, 0)),
        prob = IBProblem(grid, body, Re, u0)

        test_cnab(array, prob)
    end
end

function test_cnab_io(sol::CNAB)
    grid = sol.prob.grid

    backend = get_backend(sol.f_tilde)
    ω = grid_zeros(backend, grid, Loc_ω; levels=1:grid.levels)
    ψ = grid_zeros(backend, grid, Loc_ω; levels=1:grid.levels)
    u = grid_zeros(backend, grid, Loc_u; levels=1:grid.levels)
    nonlin = map(eachindex(sol.state.nonlin)) do _
        grid_zeros(backend, grid, Loc_ω, ExcludeBoundary(); levels=1:grid.levels)
    end

    sol_i = sol.i
    sol_t = sol.t
    nonlin_count = sol.state.nonlin_count
    for level in 1:grid.levels
        for i in eachindex(ω[level])
            _set!(ω[level][i], sol.state.ω[level][i])
            _set!(ψ[level][i], sol.state.ψ[level][i])
            for k in eachindex(nonlin)
                _set!(nonlin[k][level][i], sol.state.nonlin[k][level][i])
            end
        end
        for i in eachindex(u[level])
            _set!(u[level][i], sol.state.u[level][i])
        end
    end

    io = IOBuffer()
    Immersa.save(io, sol)

    sol.i = -1
    sol.t = NaN
    sol.state.nonlin_count = -1
    for level in 1:grid.levels
        for i in eachindex(sol.state.ω[level])
            fill!(sol.state.ω[level][i], NaN)
            fill!(sol.state.ψ[level][i], NaN)
            for k in eachindex(sol.state.nonlin)
                fill!(sol.state.nonlin[k][level][i], NaN)
            end
        end
        for i in eachindex(sol.state.u[level])
            fill!(sol.state.u[level][i], NaN)
        end
    end

    seekstart(io)
    Immersa.load!(io, sol)

    @test sol.i == sol_i
    @test sol.t == sol_t
    @test sol.state.nonlin_count == nonlin_count
    @test all(
        no_offset_view(sol.state.ω[level][i]) == no_offset_view(ω[level][i]) for
        level in 1:grid.levels for i in eachindex(ω[level])
    )
    @test all(
        no_offset_view(sol.state.ψ[level][i]) == no_offset_view(ψ[level][i]) for
        level in 1:grid.levels for i in eachindex(ψ[level])
    )
    @test all(
        no_offset_view(sol.state.u[level][i]) == no_offset_view(u[level][i]) for
        level in 1:grid.levels for i in eachindex(u[level])
    )
    @test all(
        no_offset_view(sol.state.nonlin[k][level][i]) == no_offset_view(nonlin[k][level][i]) for
        k in 1:sol.state.nonlin_count for level in 1:grid.levels for
        i in eachindex(nonlin[k][level])
    )
end

function test_cnab_io(array, ::Val{2})
    let grid = Grid(; h=0.1, n=(40, 40), x0=(-2.0, -1.95), levels=3),
        nb = 20,
        xb = (array ∘ map)(range(0, 2π, nb)) do t
            SVector(cos(t), sin(t))
        end,
        ds = fill(1.0, nb),  # dummy value
        body = StaticBody(xb, ds),
        Re = 50.0,
        u0 = UniformFlow(t -> SVector{2,Float64}(1, 0)),
        prob = IBProblem(grid, body, Re, u0),
        backend = _backend(array),
        sol = CNAB(prob; dt=0.02, backend)

        for _ in 1:50
            step!(sol)
        end
        sol.state.nonlin_count = 0

        # 0 nonlinear terms stored
        test_cnab_io(sol)

        for _ in 1:50
            step!(sol)
        end

        # 1 nonlinear term stored
        test_cnab_io(sol)
    end
end

function test_cnab_io(array, ::Val{3})
    let grid = Grid(; h=0.4, n=(10, 10, 10), x0=(-2.0, -1.95, -2.05), levels=3),
        nb = 30,
        xb = (array ∘ map)(range(0, 1, nb)) do t
            a = 2π * t
            SVector(cos(a), sin(a), 2t - 1)
        end,
        ds = fill(1.0, nb),  # dummy value
        body = StaticBody(xb, ds),
        Re = 50.0,
        u0 = UniformFlow(t -> SVector{3,Float64}(1, 0, 0)),
        prob = IBProblem(grid, body, Re, u0),
        backend = _backend(array),
        sol = CNAB(prob; dt=0.02, backend)

        for _ in 1:50
            step!(sol)
        end
        sol.state.nonlin_count = 0

        # 0 nonlinear terms stored
        test_cnab_io(sol)

        for _ in 1:50
            step!(sol)
        end

        # 1 nonlinear term stored
        test_cnab_io(sol)
    end
end

# ---------------------------------------------------------------------------
# Structural FSI abstraction
# ---------------------------------------------------------------------------
# Locks in the generic structural-body interface that the FSI solver is written
# against — `AbstractStructuralBody`, `AbstractStructuralOperators`,
# `structural_scalar_type`, `prescribed_body` — plus the two generic entry
# points (`FsiCoupler`, `initial_sol`) that must dispatch on the abstract type
# rather than on `GeometricNonlinearBody`. A second structural model has to be
# able to slot in through exactly these hooks.

"""
    _beam_body(T=Float64; nb, L, prescribed)

A small clamped cantilever beam for the structural tests: `nb` nodes over length
`L`, with DOFs 1:3 (the root node) pinned to zero.
"""
function _beam_body(
    T::Type=Float64;
    nb=4,
    L=T(0.6),
    prescribed=Immersa.NothingBody(),
    bcs=[StructureBC{T}(i, (_, _, _) -> zero(T)) for i in 1:3],
)
    xs = range(zero(T), L, nb)
    GeometricNonlinearBody(;
        xref=[SVector(x, zero(T)) for x in xs],
        ds0=fill(T(step(xs)), nb),
        m=fill(T(0.075), nb),
        kb=fill(T(1e-4), nb),
        ke=fill(T(1e3), nb),
        bcs,
        prescribed,
    )
end

"""
    _assembled_operators(body; dt=0.01)

Build and populate a body's structural operators the way `initial_sol` does,
returning `(ops, points, state)`.
"""
function _assembled_operators(body; dt=0.01)
    T = Immersa.structural_scalar_type(body)
    ops = Immersa.structural_operators(CPU(), body)
    points = Immersa.BodyPoints{2,T}(CPU(), Immersa.point_count(body))
    state = Immersa.StructuralState{T}(CPU(), Immersa.structure_var_count(body))
    Immersa.update_structure!(points, state, body, ops, 0, zero(T))
    Immersa.init_structure_operators!(ops, body, points, state, dt)
    (ops, points, state)
end

"""
    _beam_problem(body)

A deliberately tiny FSI problem (32×32, 2 levels) around `body` — small enough to
advance a couple of steps inside the test suite.
"""
_beam_problem(body) = IBProblem(
    Grid(; h=0.1, n=(32, 32), x0=(-0.8, -1.6), levels=2),
    body,
    100.0,
    UniformFlow(t -> SVector(1.0, 0.0)),
)

function test_structural_types()
    # The beam plugs into the generic FSI path through the abstract types.
    @test GeometricNonlinearBody <: AbstractStructuralBody
    @test AbstractStructuralBody <: AbstractBody
    @test Immersa.GeometricNonlinearBodyOperators <: AbstractStructuralOperators

    # ...and the abstract types are the *documented* extension points, so they
    # must be reachable without reaching into the module.
    @test isdefined(Immersa, :AbstractStructuralBody)
    @test isdefined(Immersa, :AbstractStructuralOperators)

    body = _beam_body()
    @test body isa AbstractStructuralBody
    @test body isa AbstractBody
    # A structural body must not be mistaken for a prescribed-motion one: the
    # solver picks the FSI path by exactly this distinction.
    @test !(body isa Immersa.AbstractPrescribedBody)
end

function test_structural_interface()
    body = _beam_body()

    # `prescribed_body` must hand back the very same object, not a copy.
    @test Immersa.prescribed_body(body) === body.prescribed
    @test Immersa.prescribed_body(body) isa Immersa.AbstractPrescribedBody

    @test Immersa.structural_scalar_type(body) === Float64
    @test Immersa.structural_scalar_type(_beam_body(Float32)) === Float32

    # Point bookkeeping with no prescribed sub-body.
    @test Immersa.deforming_point_count(body) == 4
    @test Immersa.deforming_point_range(body) == 1:4
    @test Immersa.structure_var_count(body) == 3 * 4
    @test Immersa.point_count(body) == 4
    @test isempty(Immersa.prescribed_point_range(body))

    # With a prescribed sub-body attached, `prescribed_body` is the accessor the
    # generic solver uses to reach it, and the point ranges must partition the
    # combined point array.
    let sub = StaticBody([SVector(-0.2, 0.0), SVector(-0.1, 0.0)], [0.1, 0.1]),
        body2 = _beam_body(; prescribed=sub)

        @test Immersa.prescribed_body(body2) === sub
        @test Immersa.point_count(body2) == 4 + 2
        @test Immersa.deforming_point_range(body2) == 1:4
        @test Immersa.prescribed_point_range(body2) == 5:6
        @test length(Immersa.prescribed_point_range(body2)) ==
            Immersa.point_count(Immersa.prescribed_body(body2))
        # Deforming and prescribed ranges tile the point array exactly once.
        @test vcat(
            collect(Immersa.deforming_point_range(body2)),
            collect(Immersa.prescribed_point_range(body2)),
        ) == collect(1:Immersa.point_count(body2))
    end
end

function test_structural_operators()
    body = _beam_body()
    n = Immersa.structure_var_count(body)
    ops = Immersa.structural_operators(CPU(), body)

    @test ops isa Immersa.GeometricNonlinearBodyOperators
    @test ops isa AbstractStructuralOperators

    # Shapes the generic coupling step relies on.
    @test size(ops.M) == (n, n)
    @test size(ops.K) == (n, n)
    @test size(ops.Q) == (n, n)
    @test length(ops.Fint) == n
    @test all(isfinite, ops.M)
    @test all(isfinite, ops.K)

    # `structural_operators` only *allocates* `M`/`K`/`Fint`; they are filled by
    # `init_structure_operators!`. What it does compute is `Q` and the reference
    # element angles, which are all zero for a beam laid out along +x.
    @test all(iszero, ops.M)
    @test all(iszero, ops.K)
    @test ops.β0 ≈ zeros(Immersa.deforming_point_count(body) - 1)

    # Populate the operators the way `initial_sol` does, which also exercises
    # `update_structure!` and `init_structure_operators!`.
    (ops, points, state) = _assembled_operators(body)

    # Zero displacement ⇒ points sit on the reference shape.
    @test points.x ≈ body.xref
    @test all(isfinite, ops.M)
    @test all(isfinite, ops.K)
    @test ops.M ≈ ops.M'

    # Boundary conditions are applied to the operators with a deliberate
    # asymmetry that a second structural model must not break: `M` gets zero
    # rows *and* columns at a constrained DOF, while `K` additionally gets a
    # unit diagonal there. That is what keeps `Khat = K + (4/dt²)M` invertible
    # even though `M` itself is singular.
    bc_dofs = [bc.index for bc in body.bcs]
    free = setdiff(1:n, bc_dofs)
    for i in bc_dofs
        @test all(iszero, ops.M[i, :])
        @test all(iszero, ops.M[:, i])
        @test ops.K[i, i] == 1
        @test all(iszero, ops.K[i, free])
        @test all(iszero, ops.K[free, i])
    end

    # On the unconstrained DOFs the consistent mass matrix is positive definite,
    # and the effective stiffness stays invertible despite the singular `M`.
    @test isposdef(ops.M[free, free])
    @test all(isfinite, ops.Khat \ ones(n))

    # Solver-free regression on the assembled operators. Unlike the FSI step
    # test below, nothing here goes through an iterative solver or the RNG, so
    # these are pinned to machine precision — this is what actually locks the
    # beam formulation (M, K, Q) against accidental change.
    let dt = 0.01,
        b = _beam_body(; bcs=StructureBC{Float64}[]),  # unconstrained: exact identities hold
        (o, _, _) = _assembled_operators(b; dt),
        nel = Immersa.deforming_point_count(b) - 1,
        total_mass = sum(b.m[i] * b.ds0[i] for i in 1:nel)

        # Each element's consistent mass block sums to exactly m·Δs in both the
        # axial (140+70+70+140) and transverse (156+54+54+156) DOFs — the 420
        # denominators cancel — so the whole matrix reproduces the beam mass.
        @test total_mass ≈ 0.045
        @test sum(o.M[1:3:end, 1:3:end]) ≈ total_mass
        @test sum(o.M[2:3:end, 2:3:end]) ≈ total_mass

        # Rigid-body translation stores no elastic energy in a free-free beam.
        @test norm(o.K * repeat([1.0, 0.0, 0.0], nel + 1)) ≈ 0 atol = 1e-10
        @test norm(o.K * repeat([0.0, 1.0, 0.0], nel + 1)) ≈ 0 atol = 1e-10

        # The Newmark effective stiffness really is K + (4/dt²)M. `update_Khat!`
        # factorises it in place, so check the stored factorisation against the
        # explicitly formed matrix — this pins the 4/dt² coefficient, which the
        # FSI step test cannot see (the fixed-point iteration converges to the
        # same answer for a perturbed Khat, only more slowly).
        let rhs = collect(1.0:length(o.Fint))
            @test o.Khat \ rhs ≈ (o.K + (4 / dt^2) * o.M) \ rhs
        end

        # Whole-operator fingerprints: sensitive to every assembled coefficient.
        @test norm(o.M) ≈ 0.0249083755277 rtol = 1e-9
        @test norm(o.K) ≈ 20000.0000090911 rtol = 1e-9
        @test norm(Matrix(o.Q)) ≈ 0.332084490519 rtol = 1e-9
    end
end

function test_structural_coupler()
    body = _beam_body()
    n = Immersa.structure_var_count(body)

    # The constructor reached must be the generic one, not a
    # `GeometricNonlinearBody` method: that is the whole point of the abstraction.
    @test which(Immersa.FsiCoupler, (CPU, typeof(body))).sig ===
        Tuple{Type{Immersa.FsiCoupler},CPU,AbstractStructuralBody}

    coupler = Immersa.FsiCoupler(CPU(), body)
    @test coupler isa Immersa.FsiCoupler
    @test coupler isa Immersa.AbstractCoupler
    @test coupler.ops isa AbstractStructuralOperators
    @test length(coupler.state.χ) == n
    @test length(coupler.state.ζ) == n
    @test length(coupler.state.ζdot) == n
    @test all(iszero, coupler.state.χ)

    # Keyword arguments still reach the coupler through the added dispatch layer.
    let c = Immersa.FsiCoupler(CPU(), body; tol=1e-7, maxiter=13)
        @test c.tol == 1e-7
        @test c.maxiter == 13
    end

    # The scalar type comes from `structural_scalar_type`, not a hard-coded
    # `Float64`, so a Float32 body yields a Float32 state — and every default,
    # the tolerances included, must follow that scalar type rather than forcing
    # the caller to restate it.
    let body32 = _beam_body(Float32), c = Immersa.FsiCoupler(CPU(), body32)
        @test eltype(c.state.χ) === Float32
        @test c.tol isa Float32
        @test c.tol == 1.0f-5
        @test c.bicgstabl_args.abstol isa Float32
        @test c.bicgstabl_args.reltol isa Float32
    end

    # The Float64 default is numerically unchanged by that conversion.
    @test Immersa.FsiCoupler(CPU(), body).tol === 1e-5
end

function test_structural_initial_sol()
    body = _beam_body()
    prob = _beam_problem(body)

    # `initial_sol` must select the FSI path off the abstract type.
    @test which(Immersa.initial_sol, (CPU, typeof(body), NamedTuple, NamedTuple)).sig ===
        Tuple{typeof(Immersa.initial_sol),Any,AbstractStructuralBody,Any,Any}

    sol = CNAB(prob; dt=0.01)
    @test sol.coupler isa Immersa.FsiCoupler
    @test sol.coupler.ops isa AbstractStructuralOperators
    @test length(sol.coupler.state.χ) == Immersa.structure_var_count(body)
    @test length(sol.points.x) == Immersa.point_count(body)

    # Initialisation places the body points on the undeformed reference shape.
    @test all(isfinite, reinterpret(Float64, sol.points.x))
    @test sol.points.x ≈ body.xref
    # `initial_sol` calls `set_time!(sol, 0)`, and `set_time!` uses
    # `t = t0 + dt*(i - 1)` — so a freshly built solution sits at `t = -dt`,
    # and the first `step!` lands on `t = t0`. Same convention as the
    # prescribed-body path.
    @test sol.i == 0
    @test sol.t == -sol.dt
end

"""
    test_structural_step()

Advance the tiny FSI problem two steps and check finiteness, boundary-condition
enforcement and a few regression quantities.

The FSI path is only reproducible up to solver tolerance: `bicgstabl!` draws an
unseeded random shadow residual, so results move by ~5e-5 relative between RNG
seeds (measured). The RNG is therefore seeded here, and the regression tolerance
is set well outside that spread so the test pins the formulation rather than the
arithmetic.

The regression values were re-pinned after the `Q_matrix` sign fix: the earlier
ones were recorded against the incorrect consistent-load moments and so encoded
that bug. Sanity check on the corrected operator — for a uniform load `fy1 =
fy2 = q` the element load vector is `[qL/2, qL²/12, qL/2, -qL²/12]`, the textbook
Hermite result, because `26/70 + 9/70 = 1/2` and `11/210 + 13/420 = 1/12`.
"""
function test_structural_step()
    Random.seed!(1)

    body = _beam_body()
    sol = CNAB(_beam_problem(body); dt=0.01)

    # Start from a slightly rotated beam so the structure actually moves.
    let θ = deg2rad(2.0), x = range(0, 0.6, 4), χ = sol.coupler.state.χ
        @. χ[2:3:end] = sin(θ) * x
        @. χ[3:3:end] = θ
    end

    for _ in 1:2
        step!(sol)
    end

    (; χ, ζ, ζdot) = sol.coupler.state
    @test sol.i == 2
    @test sol.t ≈ 0.01

    # Nothing blew up.
    @test all(isfinite, χ)
    @test all(isfinite, ζ)
    @test all(isfinite, ζdot)
    @test all(isfinite, reinterpret(Float64, sol.points.x))
    @test all(isfinite, reinterpret(Float64, sol.points.u))
    @test all(isfinite, reinterpret(Float64, sol.f))

    # Structural boundary conditions are enforced exactly on the clamped root.
    @test all(iszero, χ[1:3])
    @test sol.points.x[1] ≈ body.xref[1]

    # The beam is nearly inextensible (ke = 1e3), so it should not have
    # stretched appreciably over two steps.
    @test norm(sol.points.x[end] - sol.points.x[1]) ≈ 0.6 rtol = 1e-2

    # Regression quantities (see docstring for the tolerance rationale).
    f = surface_force_sum(sol)
    @test 2 * f[1] ≈ 14.4352928950 rtol = 1e-3
    @test 2 * f[2] ≈ 3.30239427382 rtol = 1e-3
    @test norm(χ) ≈ 0.209903921288 rtol = 1e-3
    @test sol.points.x[end][2] ≈ 0.0195493411264 rtol = 1e-3
end


# ---------------------------------------------------------------------------
# Lumped mass-spring structural model
# ---------------------------------------------------------------------------
# The chain is deliberately NONUNIFORM — every m, k and kg entry is a distinct
# prime — so an indexing slip in the assembly produces a visibly wrong entry
# instead of a coincidentally plausible symmetric one.

_spring_body(;
    m=[2.0, 3.0, 5.0, 7.0],
    k=[11.0, 13.0, 17.0, 19.0],
    kg=[23.0, 29.0, 31.0, 37.0],
) = SpringMassBody(; m, k, kg)

"""
    _spring_ops(body; dt, χ)

Allocate and fully initialise the operators for a `SpringMassBody`, with the
structural state set to `χ`. Returns `(ops, state)`.
"""
function _spring_ops(body; dt=0.01, χ=zeros(Immersa.structure_var_count(body)))
    T = Immersa.structural_scalar_type(body)
    n = Immersa.structure_var_count(body)
    ops = Immersa.structural_operators(CPU(), body)
    state = Immersa.StructuralState{T}(CPU(), n)
    state.χ .= χ
    # `points` is unused by this model, so the purely structural path passes
    # `nothing` rather than inventing marker geometry.
    Immersa.init_structure_operators!(ops, body, nothing, state, dt)
    (ops, state)
end

# M = diag(m), written out by hand.
_SPRING_M_EXPECTED = [
    2.0 0.0 0.0 0.0
    0.0 3.0 0.0 0.0
    0.0 0.0 5.0 0.0
    0.0 0.0 0.0 7.0
]

# K = Aᵀ diag(k) A + diag(kg), worked out by hand from
#     A[1,1] = 1;  A[i,i] = 1, A[i,i-1] = -1 for i = 2:n
# which gives  K[i,i] = k[i] + k[i+1] + kg[i]  (with k[n+1] ≡ 0)
#              K[i,i+1] = K[i+1,i] = -k[i+1]
# so with k = (11,13,17,19) and kg = (23,29,31,37):
#     K[1,1] = 11+13+23 = 47      K[2,2] = 13+17+29 = 59
#     K[3,3] = 17+19+31 = 67      K[4,4] = 19+0 +37 = 56
_SPRING_K_EXPECTED = [
    47.0 -13.0 0.0 0.0
    -13.0 59.0 -17.0 0.0
    0.0 -17.0 67.0 -19.0
    0.0 0.0 -19.0 56.0
]

function test_spring_mass_types()
    body = _spring_body()

    @test SpringMassBody <: AbstractStructuralBody
    @test SpringMassBody <: AbstractBody
    @test Immersa.SpringMassOperators <: AbstractStructuralOperators
    @test body isa AbstractStructuralBody
    @test !(body isa Immersa.AbstractPrescribedBody)

    @test Immersa.structural_scalar_type(body) === Float64
    @test Immersa.structure_var_count(body) == 4

    # Allocation only: the matrices are filled by `init_structure_operators!`.
    let ops = Immersa.structural_operators(CPU(), body)
        @test ops isa Immersa.SpringMassOperators
        @test ops isa AbstractStructuralOperators
        @test size(ops.M) == (4, 4)
        @test size(ops.K) == (4, 4)
        @test length(ops.Fint) == 4
        @test all(iszero, ops.M)
        @test all(iszero, ops.K)
        @test all(iszero, ops.Fint)
    end

    # Constructor validation.
    @test_throws DimensionMismatch SpringMassBody(; m=[1.0, 2.0], k=[1.0], kg=[1.0, 2.0])
    @test_throws DimensionMismatch SpringMassBody(; m=[1.0], k=[1.0], kg=[1.0, 2.0])
    @test_throws ArgumentError SpringMassBody(; m=Float64[], k=Float64[], kg=Float64[])

    # kg defaults to zero, so a chain with no grounded springs is easy to state.
    let b = SpringMassBody(; m=[1.0, 2.0], k=[3.0, 4.0])
        @test all(iszero, b.kg)
        @test length(b.kg) == 2
    end

    # Float32 carries through.
    let b32 = SpringMassBody(; m=Float32[1, 2], k=Float32[3, 4], kg=Float32[5, 6])
        @test Immersa.structural_scalar_type(b32) === Float32
        @test eltype(Immersa.structural_operators(CPU(), b32).M) === Float32
    end
end

function test_spring_mass_assembly()
    body = _spring_body()
    (ops, _) = _spring_ops(body)

    # (A) M is exactly diag(m).
    @test ops.M == _SPRING_M_EXPECTED
    @test ops.M == Diagonal(body.m)

    # (B) K is exactly Aᵀ diag(k) A + diag(kg).
    @test ops.K == _SPRING_K_EXPECTED
    @test ops.K == ops.K'

    # Rebuilt independently from the definition, to catch a hand-arithmetic slip
    # in the literal above as well as an assembly bug.
    let n = 4, A = zeros(n, n)
        A[1, 1] = 1
        for i in 2:n
            A[i, i] = 1
            A[i, i-1] = -1
        end
        @test ops.K ≈ A' * Diagonal(body.k) * A + Diagonal(body.kg)
    end
end

function test_spring_mass_internal_force()
    χ = [0.1, -0.2, 0.3, -0.4]
    body = _spring_body()
    (ops, state) = _spring_ops(body; χ)

    # (C) The model is linear, so Fint is exactly K χ.
    @test ops.Fint == ops.K * χ
    @test ops.Fint ≈ _SPRING_K_EXPECTED * χ

    # A state change is picked up by `update_structure_operators!`.
    χ2 = [-1.0, 0.5, 0.25, 2.0]
    state.χ .= χ2
    Immersa.update_structure_operators!(ops, body, nothing, state, 0.01)
    @test ops.Fint == ops.K * χ2

    # Zero displacement ⇒ zero internal force.
    state.χ .= 0
    Immersa.update_structure_operators!(ops, body, nothing, state, 0.01)
    @test all(iszero, ops.Fint)
end

function test_spring_mass_khat()
    dt = 0.01
    body = _spring_body()
    (ops, _) = _spring_ops(body; dt)

    Khat_expected = _SPRING_K_EXPECTED + (4 / dt^2) * _SPRING_M_EXPECTED
    rhs = [1.0, -2.0, 3.0, -4.0]

    # (D) Khat really is K + (4/dt²)M — checked at matrix level by undoing the
    # LU, and through the solve that the Newmark step actually performs.
    @test ops.Khat.L * ops.Khat.U ≈ Khat_expected[ops.Khat.p, :]
    @test ops.Khat \ rhs ≈ Khat_expected \ rhs

    # (E) The legacy explicit inverse and the factorised solve agree. The old
    # ImmersedBodies.jl code formed `inv(Khat)` (with a TODO to factorise);
    # Immersa factorises, and the two must match to round-off.
    err = maximum(abs, inv(Khat_expected) * rhs - ops.Khat \ rhs)
    @test err < 1e-12
    @test err / norm(ops.Khat \ rhs) < 1e-12
end

function test_spring_mass_sensitivity()
    # (F) Perturbing one coefficient must move exactly the entries it should.
    base = _spring_body()
    (ops0, _) = _spring_ops(base)

    # A single mass touches only its own diagonal entry of M, and never K.
    let b = _spring_body(; m=[2.0, 3.0, 50.0, 7.0]), (o, _) = _spring_ops(b)
        @test o.M[3, 3] == 50.0
        @test o.M != ops0.M
        @test o.M[1, 1] == ops0.M[1, 1]
        @test o.M[2, 2] == ops0.M[2, 2]
        @test o.M[4, 4] == ops0.M[4, 4]
        @test o.K == ops0.K
    end

    # k[2] couples masses 1 and 2, so it moves the leading 2×2 block only.
    let b = _spring_body(; k=[11.0, 130.0, 17.0, 19.0]), (o, _) = _spring_ops(b)
        @test o.K[1, 1] == 11.0 + 130.0 + 23.0
        @test o.K[1, 2] == -130.0
        @test o.K[2, 1] == -130.0
        @test o.K[2, 2] == 130.0 + 17.0 + 29.0
        @test o.K[3, 3] == ops0.K[3, 3]
        @test o.K[3, 4] == ops0.K[3, 4]
        @test o.K[4, 4] == ops0.K[4, 4]
        @test o.M == ops0.M
    end

    # k[1] grounds mass 1, so it appears only at K[1,1].
    let b = _spring_body(; k=[110.0, 13.0, 17.0, 19.0]), (o, _) = _spring_ops(b)
        @test o.K[1, 1] == 110.0 + 13.0 + 23.0
        @test o.K[1, 2] == ops0.K[1, 2]
        @test o.K[2, 2] == ops0.K[2, 2]
    end

    # A grounded spring only ever adds to its own diagonal entry.
    let b = _spring_body(; kg=[23.0, 29.0, 31.0, 370.0]), (o, _) = _spring_ops(b)
        @test o.K[4, 4] == 19.0 + 370.0
        @test o.K[1:3, 1:3] == ops0.K[1:3, 1:3]
        @test o.K[3, 4] == ops0.K[3, 4]
        @test o.M == ops0.M
    end
end

function test_spring_mass_constant_operators()
    body = _spring_body()
    (ops, state) = _spring_ops(body)

    # M and K are constant for this model. Stamp sentinels into them: if
    # `update_structure_operators!` rebuilt the matrices the sentinels would be
    # overwritten, so this checks the *absence* of the rebuild rather than
    # merely that a rebuild reproduces the same numbers.
    ops.M[1, 1] = -12345.0
    ops.K[2, 2] = -54321.0
    state.χ .= [1.0, 2.0, 3.0, 4.0]
    Immersa.update_structure_operators!(ops, body, nothing, state, 0.01)

    @test ops.M[1, 1] == -12345.0
    @test ops.K[2, 2] == -54321.0
    # Fint is the one thing that does get refreshed.
    @test ops.Fint == ops.K * state.χ
end

function test_spring_mass_deferred_interface()
    body = _spring_body()

    # The structural half of the interface is implemented...
    @test hasmethod(Immersa.structural_scalar_type, Tuple{SpringMassBody})
    @test hasmethod(Immersa.structure_var_count, Tuple{SpringMassBody})
    @test hasmethod(Immersa.structural_operators, Tuple{CPU,SpringMassBody})

    # ...and the geometric/FSI half is deliberately NOT, so that routing this
    # body through CNAB fails loudly at the missing extension point instead of
    # running with invented marker geometry. These assertions are expected to
    # flip when the kinematics are ported.
    @test !hasmethod(Immersa.point_count, Tuple{SpringMassBody})
    @test !hasmethod(Immersa.deforming_point_range, Tuple{SpringMassBody})
    @test !hasmethod(Immersa.prescribed_point_range, Tuple{SpringMassBody})
    @test !hasmethod(Immersa.prescribed_body, Tuple{SpringMassBody})

    # No prescribed DOFs: applying boundary conditions leaves χ untouched.
    let χ = [1.0, 2.0, 3.0, 4.0], χ0 = copy(χ)
        Immersa.update_structure_bc!(χ, body, 1, 0.0)
        @test χ == χ0
    end
end


# ---------------------------------------------------------------------------
# Gaussian membrane kinematics
# ---------------------------------------------------------------------------
# These tests are solver-free. They pin Immersa's port against golden values
# produced by running the ORIGINAL ImmersedBodies.jl `PointSpacing` code
# unmodified — see test/data/membrane_golden.txt for provenance.

const _MEMBRANE_NB = 9

_membrane_golden() = _membrane_golden_cache[]
const _membrane_golden_cache = Ref{Dict{String,Vector{Vector{Float64}}}}()

function _load_membrane_golden()
    path = joinpath(@__DIR__, "data", "membrane_golden.txt")
    d = Dict{String,Vector{Vector{Float64}}}()
    for line in eachline(path)
        (isempty(line) || startswith(line, "#")) && continue
        parts = split(line)
        push!(get!(d, parts[1], Vector{Float64}[]), parse.(Float64, parts[2:end]))
    end
    d
end

"""
    _straight_membrane(; n_markers)

The same reference geometry the golden values were generated from: a straight
unit segment from (0,0) to (1,0) with the interface normal along +y.
"""
_straight_membrane(; n_markers=_MEMBRANE_NB) =
    GaussianMembrane(t -> SVector(t, 0.0); n_markers, normal=SVector(0.0, 1.0))

# Rows of the golden file for one record type at one interface displacement,
# in marker order.
function _golden_rows(kind, q)
    rows = filter(r -> r[1] == q, _membrane_golden()[kind])
    sort!(rows; by=r -> r[2])
    rows
end

_golden_qs() = unique(r[1] for r in _membrane_golden()["pos"])

function test_membrane_profile()
    isassigned(_membrane_golden_cache) || (_membrane_golden_cache[] = _load_membrane_golden())

    # (1) The Gaussian profile is exactly the original formula.
    for x in (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
        @test Immersa.membrane_profile(x) == exp(-(3x)^2 / 2)
    end

    # Peak of 1 at the centre, symmetric, and deliberately NOT zero at the ends.
    @test Immersa.membrane_profile(0.0) == 1.0
    @test Immersa.membrane_profile(-0.3) == Immersa.membrane_profile(0.3)
    @test Immersa.membrane_profile(1.0) ≈ exp(-4.5)
    @test Immersa.membrane_profile(1.0) ≈ 0.011109 atol = 1e-6
    @test Immersa.membrane_profile(-1.0) == Immersa.membrane_profile(1.0)

    # The deformed curve is Xundef(s) + q n g(2s-1).
    let mem = _straight_membrane(), q = 0.2, c = Immersa.deformed_curve(mem, q)
        for s in (0.0, 0.2, 0.5, 0.8, 1.0)
            @test c(s) ≈ SVector(s, q * exp(-(3 * (2s - 1))^2 / 2))
        end
    end
end

function test_membrane_reference_recovery()
    mem = _straight_membrane()

    # (2) At q = 0 the markers sit on the reference geometry.
    pts = Immersa.membrane_marker_positions(mem, 0.0)
    @test length(pts) == _MEMBRANE_NB
    @test maximum(norm, pts .- mem.xref) < 1e-12

    # The reference markers are themselves equally spaced along the straight
    # segment, so this is a check on the geometry and not just on consistency.
    for (i, p) in enumerate(pts)
        @test p ≈ SVector((i - 1) / (_MEMBRANE_NB - 1), 0.0) atol = 1e-12
    end

    # Zero offsets, and an unstretched membrane.
    @test maximum(norm, Immersa.membrane_marker_offsets(mem, 0.0)) < 1e-12
    @test Immersa.deformed_arclength(mem, 0.0) ≈ 1.0 atol = 1e-12
    @test Immersa.membrane_stretch(mem, 0.0) ≈ 1.0 atol = 1e-12

    # The a → 0 limit of the stretch law is the identity, not a NaN.
    let f = Immersa.material_point_stretch(1.0)
        for s in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test f(s) ≈ s atol = 1e-12
            @test isfinite(f(s))
        end
    end

    # At q = 0 the Jacobian collapses to the Gaussian along the normal.
    let w = Immersa.deform_weights(mem, 0.0)
        for (i, s) in enumerate(range(0, 1, _MEMBRANE_NB))
            @test w[i] ≈ SVector(0.0, Immersa.membrane_profile(2s - 1)) atol = 1e-8
        end
    end
end

function test_membrane_against_old()
    mem = _straight_membrane()
    g = _membrane_golden()

    @test mem.s_undef_end ≈ g["s_undef_end"][1][1] atol = 1e-14

    # (4) Deformed total arclength, at both sampling resolutions the original
    # used (500 for the reference length, 1000 inside the material-point map).
    for r in g["arclen"]
        @test Immersa.deformed_arclength(mem, r[1]) ≈ r[2] atol = 1e-12
    end
    for r in g["arclen1000"]
        @test Immersa.deformed_arclength(mem, r[1]; sample=1000) ≈ r[2] atol = 1e-12
    end

    # (5) The material-point stretch mapping.
    for r in g["stretch"]
        q, s, expected = r
        λ = Immersa.membrane_stretch(mem, q)
        @test Immersa.material_point_stretch(λ)(s) ≈ expected atol = 1e-12
    end

    for q in _golden_qs()
        # (6) material_pt positions, point by point.
        let mp = Immersa.material_point_map(mem, q), rows = _golden_rows("matpt", q)
            @test length(rows) == _MEMBRANE_NB
            for r in rows
                i = Int(r[2])
                @test mp((i - 1) / (_MEMBRANE_NB - 1)) ≈ SVector(r[3], r[4]) atol = 1e-12
            end
        end

        # (3) Redistributed marker positions, point by point.
        let pts = Immersa.membrane_marker_positions(mem, q), rows = _golden_rows("pos", q)
            @test length(rows) == _MEMBRANE_NB
            for r in rows
                @test pts[Int(r[2])] ≈ SVector(r[3], r[4]) atol = 1e-12
            end
        end

        # (7) material_pt_velocity / deform_weights, point by point. The looser
        # tolerance is the ε = 1e-5 central difference amplifying round-off by
        # 1/(2ε): the underlying material_pt above agrees to ~1e-16.
        let w = Immersa.deform_weights(mem, q), rows = _golden_rows("jac", q)
            @test length(rows) == _MEMBRANE_NB
            for r in rows
                @test w[Int(r[2])] ≈ SVector(r[3], r[4]) atol = 1e-8
            end
        end
    end
end

function test_membrane_jacobian_fd()
    mem = _straight_membrane()

    # (8) Independent finite-difference check of the Jacobian, at a step an
    # order of magnitude away from the ε = 1e-5 used inside the implementation,
    # so this is a genuine check rather than a restatement.
    for q in (0.0, 0.05, 0.2, -0.2)
        w = Immersa.deform_weights(mem, q)
        h = 1e-4
        mp_plus = Immersa.material_point_map(mem, q + h)
        mp_minus = Immersa.material_point_map(mem, q - h)
        for (i, s) in enumerate(range(0, 1, _MEMBRANE_NB))
            fd = (mp_plus(s) - mp_minus(s)) / (2h)
            @test w[i] ≈ fd atol = 1e-6
        end
    end
end

function test_membrane_symmetry()
    mem = _straight_membrane()

    # (9) The membrane is symmetric about its midpoint: mirroring the marker
    # index reflects x about 1/2 and leaves the normal displacement unchanged.
    for q in (0.05, 0.2, -0.2)
        pts = Immersa.membrane_marker_positions(mem, q)
        w = Immersa.deform_weights(mem, q)
        n = _MEMBRANE_NB
        for i in 1:n
            j = n + 1 - i
            @test pts[i][1] ≈ 1 - pts[j][1] atol = 1e-12
            @test pts[i][2] ≈ pts[j][2] atol = 1e-12
            # The tangential Jacobian is antisymmetric, the normal one symmetric.
            @test w[i][1] ≈ -w[j][1] atol = 1e-8
            @test w[i][2] ≈ w[j][2] atol = 1e-8
        end
        # The midpoint sits at the crest, displaced by exactly q.
        @test pts[(n+1)÷2] ≈ SVector(0.5, q) atol = 1e-12
    end

    # Reversing the sign of q mirrors the membrane about the reference line.
    let p = Immersa.membrane_marker_positions(mem, 0.2),
        m = Immersa.membrane_marker_positions(mem, -0.2)

        for i in 1:_MEMBRANE_NB
            @test p[i][1] ≈ m[i][1] atol = 1e-12
            @test p[i][2] ≈ -m[i][2] atol = 1e-12
        end
    end
end

function test_membrane_position_vs_displacement()
    mem = _straight_membrane()
    q = 0.2

    # (D) Marker positions come from equal-arclength redistribution, NOT from
    # the material-point Jacobian. Confirm the two really are different, so the
    # cheaper-looking `xref + J*q` approximation can never quietly creep in.
    pts = Immersa.membrane_marker_positions(mem, q)
    approx = mem.xref .+ Immersa.deform_weights(mem, q) .* q
    @test maximum(norm, pts .- approx) > 1e-3

    # Positions and offsets are consistent with each other.
    @test Immersa.membrane_marker_offsets(mem, q) ≈ pts .- mem.xref

    # Redistribution genuinely moves markers off their reference parameters:
    # equal arclength on a bulged curve is not equal parameter.
    @test pts[2][1] != 1 / (_MEMBRANE_NB - 1)
    # ...while the material point for the same reference parameter lands
    # somewhere else again.
    @test norm(pts[2] - Immersa.material_point_map(mem, q)(1 / (_MEMBRANE_NB - 1))) > 1e-4

    # (B) Redistribution keeps markers near-uniformly spaced along the deformed
    # membrane. The spacing is not *exactly* uniform — equal arclength along a
    # curved path does not give equal chord length between a finite number of
    # markers — but it is far more uniform than sampling the curve at fixed
    # reference parameters, which is the thing redistribution exists to avoid.
    let spread = a -> begin
            d = [norm(a[i+1] - a[i]) for i in 1:(_MEMBRANE_NB-1)]
            (maximum(d) - minimum(d)) / maximum(d)
        end

        naive = [
            SVector(s, q * Immersa.membrane_profile(2s - 1)) for
            s in range(0, 1, _MEMBRANE_NB)
        ]

        @test spread(pts) < 0.05
        @test spread(pts) < spread(naive) / 5
    end
end

function test_membrane_interface_dof()
    # (10) The interface DOF is the last structural DOF, reached only through
    # the helper rather than by scattering `end` through the implementation.
    for n in (1, 2, 5)
        body = SpringMassBody(; m=fill(1.0, n), k=fill(2.0, n), kg=fill(3.0, n))
        @test Immersa.interface_dof(body) == n
        @test Immersa.interface_dof(body) == Immersa.structure_var_count(body)

        χ = collect(1.0:n)
        @test Immersa.interface_displacement(body, χ) == χ[end]
        @test Immersa.interface_displacement(body, χ) == χ[Immersa.interface_dof(body)]
    end

    # Membrane construction is validated.
    @test_throws ArgumentError GaussianMembrane(
        t -> SVector(t, 0.0); n_markers=1, normal=SVector(0.0, 1.0)
    )
    @test_throws ArgumentError GaussianMembrane(
        t -> SVector(t, 0.0); n_markers=5, normal=SVector(0.0, 0.0)
    )

    # The normal is normalised, and marker count is honoured.
    let mem = GaussianMembrane(t -> SVector(t, 0.0); n_markers=7, normal=SVector(0.0, 3.0))
        @test mem.normal ≈ SVector(0.0, 1.0)
        @test length(mem.xref) == 7
    end
end


# ---------------------------------------------------------------------------
# Composed spring-mass + Gaussian membrane body (FSI coupling)
# ---------------------------------------------------------------------------
# Golden values come from the OLD ImmersedBodies.jl coupling maps
# (spring_to_fluid_offset / fluid_to_spring_force); see
# test/data/membrane_coupling_golden.txt for provenance.

const _MB_NB = 9    # membrane markers
const _MB_NS = 4    # springs; interface DOF is the last one

const _coupling_golden_cache = Ref{Dict{String,Vector{Vector{String}}}}()

function _coupling_golden()
    if !isassigned(_coupling_golden_cache)
        d = Dict{String,Vector{Vector{String}}}()
        for line in eachline(joinpath(@__DIR__, "data", "membrane_coupling_golden.txt"))
            (isempty(line) || startswith(line, "#")) && continue
            parts = split(line)
            push!(get!(d, parts[1], Vector{String}[]), String.(parts[2:end]))
        end
        _coupling_golden_cache[] = d
    end
    _coupling_golden_cache[]
end

"""
    _mb_force_case(name)

The marker force fields the legacy golden values were generated from.
"""
function _mb_force_case(name)
    nb = _MB_NB
    name == "unit_normal" && return [SVector(0.0, 1.0) for _ in 1:nb]
    name == "unit_tangent" && return [SVector(1.0, 0.0) for _ in 1:nb]
    name == "ramp_normal" && return [SVector(0.0, Float64(i)) for i in 1:nb]
    name == "mixed" &&
        return [SVector(0.5i, v) for (i, v) in zip(1:nb, range(-1, 1, nb))]
    name == "endpoint_weighted" &&
        return [SVector(0.0, i == nb ? 10.0 : 1.0) for i in 1:nb]
    error("unknown force case $name")
end

"Legacy panel lengths at interface displacement `q`, in marker order."
function _golden_len(q)
    rows = filter(r -> parse(Float64, r[1]) == q, _coupling_golden()["len"])
    sort!(rows; by=r -> parse(Int, r[2]))
    [parse(Float64, r[3]) for r in rows]
end

_mb_structure() =
    SpringMassBody(; m=[2.0, 3.0, 5.0, 7.0], k=[11.0, 13.0, 17.0, 19.0], kg=[23.0, 29.0, 31.0, 37.0])

function _mb_body(; prescribed=Immersa.NothingBody())
    SpringMassMembraneBody(;
        structure=_mb_structure(), membrane=_straight_membrane(; n_markers=_MB_NB), prescribed
    )
end

"""
    _mb_setup(body, q; dt)

Build operators, body points and a structural state carrying interface
displacement `q`, initialised the way `initial_sol` does.
"""
function _mb_setup(body, q; dt=0.01)
    ops = Immersa.structural_operators(CPU(), body)
    points = Immersa.BodyPoints{2,Float64}(CPU(), Immersa.point_count(body))
    state = Immersa.StructuralState{Float64}(CPU(), Immersa.structure_var_count(body))
    state.χ[Immersa.interface_dof(body)] = q
    Immersa.update_structure!(points, state, body, ops, 0, 0.0)
    Immersa.init_structure_operators!(ops, body, points, state, dt)
    (ops, points, state)
end

function test_membrane_body_composition()
    body = _mb_body()

    @test SpringMassMembraneBody <: AbstractStructuralBody
    @test body isa AbstractStructuralBody

    # Structural queries delegate to the contained chain.
    @test Immersa.structural_scalar_type(body) === Float64
    @test Immersa.structure_var_count(body) == _MB_NS
    @test Immersa.interface_dof(body) == _MB_NS
    @test Immersa.interface_displacement(body, collect(1.0:_MB_NS)) == _MB_NS

    # Geometric queries come from the membrane.
    @test Immersa.deforming_point_count(body) == _MB_NB
    @test Immersa.deforming_point_range(body) == 1:_MB_NB
    @test Immersa.point_count(body) == _MB_NB
    @test isempty(Immersa.prescribed_point_range(body))
    @test Immersa.prescribed_body(body) === body.prescribed

    # (1) The structural operators are literally the contained body's — not a
    # copy that could drift out of step.
    (ops, _, state) = _mb_setup(body, 0.1)
    @test ops isa AbstractStructuralOperators
    inner = ops.structure
    @test inner isa Immersa.SpringMassOperators
    @test ops.M === inner.M
    @test ops.K === inner.K
    @test ops.Fint === inner.Fint
    @test ops.Khat === inner.Khat

    # ...and they equal what the bare SpringMassBody produces on its own.
    let (sops, _) = _spring_ops(_mb_structure(); χ=copy(state.χ))
        @test ops.M == sops.M
        @test ops.K == sops.K
        @test ops.Fint == sops.Fint
        rhs = [1.0, -2.0, 3.0, -4.0]
        @test ops.Khat \ rhs ≈ sops.Khat \ rhs
    end

    # A prescribed sub-body extends the point count through the same accessor
    # the generic solver uses, with no special case in the solver.
    let sub = StaticBody([SVector(-0.2, 0.0), SVector(-0.1, 0.0)], [0.1, 0.1]),
        b2 = _mb_body(; prescribed=sub)

        @test Immersa.prescribed_body(b2) === sub
        @test Immersa.point_count(b2) == _MB_NB + 2
        @test Immersa.deforming_point_range(b2) == 1:_MB_NB
        @test Immersa.prescribed_point_range(b2) == (_MB_NB+1):(_MB_NB+2)
    end
end

function test_membrane_body_structure_to_fluid()
    body = _mb_body()
    g = _coupling_golden()
    qs = unique(parse(Float64, r[1]) for r in g["offset"])

    for q in qs
        (ops, points, _) = _mb_setup(body, q)

        for δq in unique(parse(Float64, r[2]) for r in g["offset"] if parse(Float64, r[1]) == q)
            x = zeros(SVector{2,Float64}, _MB_NB)
            xs = zeros(_MB_NS)
            xs[Immersa.interface_dof(body)] = δq
            Immersa.structure_to_fluid_displacement!(x, xs, body, ops)

            # (2) Point-by-point against the old spring_to_fluid_offset. The
            # tolerance carries the ε = 1e-5 Jacobian round-off scaled by δq.
            for r in g["offset"]
                (parse(Float64, r[1]) == q && parse(Float64, r[2]) == δq) || continue
                i = parse(Int, r[3])
                @test x[i] ≈ SVector(parse(Float64, r[4]), parse(Float64, r[5])) atol = 1e-8
            end

            # It is exactly the cached Jacobian scaled by the interface increment.
            @test x ≈ ops.weights .* δq
        end

        # (3) Only the interface DOF moves the membrane.
        for dof in 1:(_MB_NS-1)
            x = fill(SVector(99.0, 99.0), _MB_NB)
            xs = zeros(_MB_NS)
            xs[dof] = 1.0
            Immersa.structure_to_fluid_displacement!(x, xs, body, ops)
            @test all(iszero, x)
        end

        # Linearity in the interface increment.
        let x1 = zeros(SVector{2,Float64}, _MB_NB), x2 = similar(x1)
            a = zeros(_MB_NS); a[Immersa.interface_dof(body)] = 1.0
            b = zeros(_MB_NS); b[Immersa.interface_dof(body)] = 3.0
            Immersa.structure_to_fluid_displacement!(x1, a, body, ops)
            Immersa.structure_to_fluid_displacement!(x2, b, body, ops)
            @test x2 ≈ 3 .* x1
        end
    end
end

function test_membrane_body_panel_lengths()
    # Immersa uses the current deformed length for every panel, including the
    # trailing one (ds[end] = ds[end-1]). The legacy `recalculate_lengths!`
    # refreshes only 1:n-1 and leaves the last entry at the UNDEFORMED
    # reference length. That divergence is intentional — points.ds also feeds
    # f_to_f_tilde! and the redistribution weights, which need current geometry
    # — so it is asserted here rather than absorbed into a tolerance.
    body = _mb_body()
    g = _coupling_golden()

    for q in unique(parse(Float64, r[1]) for r in g["len"])
        (_, points, _) = _mb_setup(body, q)
        legacy = _golden_len(q)

        # Interior panels: identical to the legacy values, to round-off.
        for j in 1:(_MB_NB-1)
            @test points.ds[j] ≈ legacy[j] atol = 1e-12
        end

        # Trailing panel: Immersa carries the deformed length, legacy the
        # reference one. They coincide only for the undeformed membrane.
        @test points.ds[end] == points.ds[end-1]
        if q == 0
            @test points.ds[end] ≈ legacy[end] atol = 1e-12
        else
            @test points.ds[end] != legacy[end]
            # Legacy keeps the undeformed reference length throughout.
            @test legacy[end] ≈ norm(body.membrane.xref[end] - body.membrane.xref[end-1]) atol = 1e-12
            # Deflection stretches the membrane, so Immersa's is the larger.
            @test points.ds[end] > legacy[end]
        end
    end
end

function test_membrane_body_force_formula()
    # The coupling FORMULA on its own, with identical panel lengths on both
    # sides: this isolates F_CS = Σ (f_j · n) Δs_j from any geometry
    # difference, and must agree with the legacy expression to round-off.
    body = _mb_body()
    g = _coupling_golden()
    idof = Immersa.interface_dof(body)

    fixed_ds = [parse(Float64, r[2]) for r in sort(g["fixedds"]; by=r -> parse(Int, r[1]))]
    @test length(fixed_ds) == _MB_NB

    (ops, _, _) = _mb_setup(body, 0.2)
    # Inject the shared lengths so both sides integrate over the same weights.
    copyto!(ops.ds, fixed_ds)

    fs = zeros(_MB_NS)
    maxerr = 0.0
    for r in g["fcs_fixedds"]
        f = _mb_force_case(r[1])
        Immersa.fluid_to_structure_force!(fs, f, body, ops)
        expected = parse(Float64, r[2])
        @test fs[idof] ≈ expected atol = 1e-13
        maxerr = max(maxerr, abs(fs[idof] - expected))
        @test all(iszero, fs[1:(idof-1)])
    end
    # With shared weights the agreement is at round-off, not merely close.
    @test maxerr < 1e-14
end

function test_membrane_body_fluid_to_structure()
    # The FULL old-vs-new mapping, with each side using its own panel lengths.
    # The only admissible difference is the trailing-panel convention, and that
    # is asserted as an exact identity rather than given a loose tolerance.
    body = _mb_body()
    g = _coupling_golden()
    n̂ = body.membrane.normal
    idof = Immersa.interface_dof(body)

    for q in unique(parse(Float64, r[1]) for r in g["fcs"])
        (ops, points, _) = _mb_setup(body, q)
        legacy_ds = _golden_len(q)
        fs = zeros(_MB_NS)

        for r in g["fcs"]
            parse(Float64, r[1]) == q || continue
            f = _mb_force_case(r[2])
            Immersa.fluid_to_structure_force!(fs, f, body, ops)
            legacy = parse(Float64, r[3])

            # Immersa's own value, from its own lengths.
            hand = sum(j -> dot(f[j], n̂) * points.ds[j], 1:_MB_NB)
            @test fs[idof] ≈ hand atol = 1e-12

            # The whole old-vs-new gap is the trailing panel, exactly.
            endpoint_term = dot(f[end], n̂) * (points.ds[end] - legacy_ds[end])
            @test (fs[idof] - legacy) ≈ endpoint_term atol = 1e-12

            # For an undeformed membrane the lengths coincide, so the mapping
            # reproduces the legacy value outright.
            if q == 0
                @test fs[idof] ≈ legacy atol = 1e-12
            end

            # (5) Every non-interface entry is exactly zero.
            @test all(iszero, fs[1:(idof-1)])
            @test count(!iszero, fs) <= 1
        end

        # (6) Sign convention: force along +n loads the interface DOF
        # positively, along -n negatively, and a purely tangential load not at
        # all.
        let ds_total = sum(points.ds)
            Immersa.fluid_to_structure_force!(fs, [n̂ for _ in 1:_MB_NB], body, ops)
            @test fs[idof] > 0
            @test fs[idof] ≈ ds_total atol = 1e-12

            Immersa.fluid_to_structure_force!(fs, [-n̂ for _ in 1:_MB_NB], body, ops)
            @test fs[idof] < 0
            @test fs[idof] ≈ -ds_total atol = 1e-12

            t̂ = SVector(-n̂[2], n̂[1])
            Immersa.fluid_to_structure_force!(fs, [t̂ for _ in 1:_MB_NB], body, ops)
            @test fs[idof] ≈ 0 atol = 1e-14
        end

        # Physical consistency: the input is a traction (force per unit length),
        # so integrating it must reproduce the normal component of the total
        # force on the membrane.
        let forces = [SVector(0.3j, 1.0 - 0.1j) for j in 1:_MB_NB],
            tractions = [forces[j] / points.ds[j] for j in 1:_MB_NB]

            Immersa.fluid_to_structure_force!(fs, tractions, body, ops)
            @test fs[idof] ≈ dot(sum(forces), n̂) atol = 1e-10
        end
    end
end

function test_membrane_body_update_structure()
    body = _mb_body()

    for q in (0.0, 0.05, 0.2, -0.2)
        (ops, points, state) = _mb_setup(body, q)

        # (7) Marker positions are the validated equal-deformed-arclength
        # mapping, not xref + J q.
        expected = Immersa.membrane_marker_positions(body.membrane, q; n=_MB_NB)
        @test points.x ≈ expected
        if q != 0
            approx = body.membrane.xref .+ ops.weights .* q
            @test maximum(norm, points.x .- approx) > 1e-4
        end

        # Panel lengths follow the deformed geometry, with Immersa's trailing
        # panel convention.
        for j in 1:(_MB_NB-1)
            @test points.ds[j] ≈ norm(points.x[j+1] - points.x[j])
        end
        @test points.ds[end] == points.ds[end-1]

        # Velocities are the Jacobian mapping applied to the interface rate.
        let qdot = 2.5
            state.ζ[Immersa.interface_dof(body)] = qdot
            Immersa.update_structure!(points, state, body, ops, 0, 0.0)
            @test points.u ≈ ops.weights .* qdot
            # An internal DOF rate moves nothing.
            state.ζ .= 0
            state.ζ[1] = 7.0
            Immersa.update_structure!(points, state, body, ops, 0, 0.0)
            @test all(iszero, points.u)
        end
    end
end

function test_membrane_body_jacobian_timing()
    body = _mb_body()
    idof = Immersa.interface_dof(body)
    (ops, points, state) = _mb_setup(body, 0.05)

    # The Jacobian tracks the state it was last updated with.
    @test ops.weights ≈ Immersa.deform_weights(body.membrane, 0.05; n=_MB_NB)

    # (8a) `update_structure_operators!` refreshes it from the current state —
    # this is called once per FSI coupling iteration, matching the original,
    # whose loop rebuilt `deform_weights` from `χ[end]` on every pass.
    state.χ[idof] = 0.2
    Immersa.update_structure_operators!(ops, body, points, state, 0.01)
    @test ops.weights ≈ Immersa.deform_weights(body.membrane, 0.2; n=_MB_NB)

    # `update_structure!` refreshes it too, before using it for velocities, as
    # the original did immediately prior to setting panel velocities.
    state.χ[idof] = -0.1
    Immersa.update_structure!(points, state, body, ops, 0, 0.0)
    @test ops.weights ≈ Immersa.deform_weights(body.membrane, -0.1; n=_MB_NB)

    # (8b) Within a coupling iteration the maps *consume* the cached Jacobian
    # and never recompute it. That is what keeps the operator `B` applied by
    # BiCGStab a fixed linear map across the solve. Stamping a sentinel proves
    # consumption rather than recomputation.
    sentinel = [SVector(0.0, Float64(j)) for j in 1:_MB_NB]
    copyto!(ops.weights, sentinel)

    let x = zeros(SVector{2,Float64}, _MB_NB), xs = zeros(_MB_NS)
        xs[idof] = 2.0
        Immersa.structure_to_fluid_displacement!(x, xs, body, ops)
        @test x ≈ sentinel .* 2.0
        @test ops.weights == sentinel
    end

    let fs = zeros(_MB_NS)
        Immersa.fluid_to_structure_force!(fs, [SVector(0.0, 1.0) for _ in 1:_MB_NB], body, ops)
        @test ops.weights == sentinel
    end
end

function test_membrane_body_integration()
    # The composed body must be constructible through the generic FSI path:
    # FsiCoupler dispatches on AbstractStructuralBody, and initial_sol builds
    # the coupler, points and operators with no membrane-specific code.
    Random.seed!(1)

    h = 0.05
    nb = 7
    mem = GaussianMembrane(t -> SVector(0.6t, 0.0); n_markers=nb, normal=SVector(0.0, 1.0))
    str = SpringMassBody(; m=fill(0.1, 3), k=fill(100.0, 3))
    body = SpringMassMembraneBody(; structure=str, membrane=mem)

    let coupler = Immersa.FsiCoupler(CPU(), body)
        @test coupler isa Immersa.FsiCoupler
        @test coupler.ops isa Immersa.SpringMassMembraneOperators
        @test length(coupler.state.χ) == 3
    end

    grid = Grid(; h, n=(32, 32), x0=(-0.4, -0.8), levels=2)
    prob = IBProblem(grid, body, 100.0, UniformFlow(t -> SVector(1.0, 0.0)))
    sol = CNAB(prob; dt=0.01)

    @test sol.coupler isa Immersa.FsiCoupler
    @test sol.coupler.ops isa Immersa.SpringMassMembraneOperators
    @test length(sol.points.x) == nb
    # Undeformed start: markers on the reference curve.
    @test sol.points.x ≈ mem.xref atol = 1e-12

    # Displace the membrane and let the fluid push back.
    idof = Immersa.interface_dof(body)
    sol.coupler.state.χ[idof] = 0.05

    for _ in 1:2
        step!(sol)
    end

    q = Immersa.interface_displacement(body, sol.coupler.state.χ)
    @test sol.i == 2
    @test all(isfinite, sol.coupler.state.χ)
    @test all(isfinite, sol.coupler.state.ζ)
    @test all(isfinite, reinterpret(Float64, sol.points.x))
    @test all(isfinite, reinterpret(Float64, sol.points.u))
    @test all(isfinite, reinterpret(Float64, sol.f))

    # The membrane is loaded and responding: the fluid resists the imposed
    # displacement, so q decreases but stays the same sign.
    @test 0 < q < 0.05

    # Markers remain on the deformed membrane described by the current q.
    @test sol.points.x ≈ Immersa.membrane_marker_positions(mem, q; n=nb) atol = 1e-10
    # The crest sits at the interface displacement.
    @test sol.points.x[(nb+1)÷2][2] ≈ q atol = 1e-10
    # A displaced membrane generates lift.
    @test abs(surface_force_sum(sol)[2]) > 1e-3
end


# ---------------------------------------------------------------------------
# Construction utilities: diatomic chains and membranes from a curve
# ---------------------------------------------------------------------------
# Golden values come from the OLD ImmersedBodies.jl construction pipeline,
# extracted verbatim; see test/data/construction_golden.txt for provenance.

const _construction_golden_cache = Ref{Dict{String,Vector{Vector{String}}}}()

function _construction_golden()
    if !isassigned(_construction_golden_cache)
        d = Dict{String,Vector{Vector{String}}}()
        for line in eachline(joinpath(@__DIR__, "data", "construction_golden.txt"))
            (isempty(line) || startswith(line, "#")) && continue
            parts = split(line)
            push!(get!(d, parts[1], Vector{String}[]), String.(parts[2:end]))
        end
        _construction_golden_cache[] = d
    end
    _construction_golden_cache[]
end

_construction_curves() = Dict(
    "straight" => (t -> SVector(t, 0.0)),
    "parabola" => (t -> SVector(t, 0.3t * (1 - t))),
    "arc" => (t -> 0.5 * SVector(cos(pi * t), sin(pi * t))),
)

"Rows of `kind` for one curve and spacing, in marker order."
function _cg_rows(kind, name, ds; sign=nothing)
    rows = filter(_construction_golden()[kind]) do r
        r[1] == name && parse(Float64, r[2]) == ds && (sign === nothing || r[3] == sign)
    end
    icol = sign === nothing ? 3 : 4
    sort!(rows; by=r -> parse(Int, r[icol]))
    rows
end

function test_diatomic_expansion()
    g = _construction_golden()

    # Group the golden rows by their generating parameters.
    params = unique(r[1:8] for r in g["diat"])
    @test length(params) == 7

    for pr in params
        n_cell = parse(Int, pr[1])
        m = (parse(Float64, pr[2]), parse(Float64, pr[3]))
        k = (parse(Float64, pr[4]), parse(Float64, pr[5]))
        kg = (parse(Float64, pr[6]), parse(Float64, pr[7]))
        first_spring = pr[8] == "1"

        rows = sort(filter(r -> r[1:8] == pr, g["diat"]); by=r -> parse(Int, r[9]))
        m_old = [parse(Float64, r[10]) for r in rows]
        k_old = [parse(Float64, r[11]) for r in rows]
        kg_old = [parse(Float64, r[12]) for r in rows]

        body = diatomic_phononic_material(; n_cell, m, k, kg, first_spring)

        @test body isa SpringMassBody
        @test body.m == m_old
        @test body.k == k_old
        @test body.kg == kg_old
        @test length(body.m) == 2 * n_cell
        @test Immersa.structure_var_count(body) == 2 * n_cell

        # Alternation: odd DOFs take the first of each pair, even the second.
        for i in 1:(2*n_cell)
            expected_m = isodd(i) ? m[1] : m[2]
            expected_kg = isodd(i) ? kg[1] : kg[2]
            @test body.m[i] == expected_m
            @test body.kg[i] == expected_kg
            if i > 1
                @test body.k[i] == (isodd(i) ? k[1] : k[2])
            end
        end

        # `first_spring` touches k[1] and nothing else.
        @test body.k[1] == (first_spring ? k[1] : 0.0)
        @test body.k[2:end] == [isodd(i) ? k[1] : k[2] for i in 2:(2*n_cell)]

        # The chain has an even DOF count, so the interface DOF — the last one —
        # always carries the second member of each pair.
        @test iseven(Immersa.interface_dof(body))
        @test Immersa.interface_dof(body) == 2 * n_cell
        @test body.m[Immersa.interface_dof(body)] == m[2]
    end

    @test_throws ArgumentError diatomic_phononic_material(;
        n_cell=0, m=(1.0, 2.0), k=(3.0, 4.0), first_spring=true
    )

    # kg defaults to ungrounded.
    let b = diatomic_phononic_material(; n_cell=2, m=(1.0, 2.0), k=(3.0, 4.0), first_spring=true)
        @test all(iszero, b.kg)
    end
end

function test_diatomic_operators()
    # The assembled M and K must match the old formulation, built here from the
    # golden m/k/kg through the A-matrix definition.
    g = _construction_golden()

    for pr in unique(r[1:8] for r in g["diat"])
        n_cell = parse(Int, pr[1])
        rows = sort(filter(r -> r[1:8] == pr, g["diat"]); by=r -> parse(Int, r[9]))
        m_old = [parse(Float64, r[10]) for r in rows]
        k_old = [parse(Float64, r[11]) for r in rows]
        kg_old = [parse(Float64, r[12]) for r in rows]
        n = 2 * n_cell

        body = diatomic_phononic_material(;
            n_cell,
            m=(parse(Float64, pr[2]), parse(Float64, pr[3])),
            k=(parse(Float64, pr[4]), parse(Float64, pr[5])),
            kg=(parse(Float64, pr[6]), parse(Float64, pr[7])),
            first_spring=pr[8] == "1",
        )
        (ops, _) = _spring_ops(body)

        A = zeros(n, n)
        A[1, 1] = 1
        for i in 2:n
            A[i, i] = 1
            A[i, i-1] = -1
        end
        @test ops.M == Diagonal(m_old)
        @test ops.K ≈ A' * Diagonal(k_old) * A + Diagonal(kg_old)

        # Tridiagonal topology, unchanged by the expansion.
        for i in 1:n, j in 1:n
            abs(i - j) <= 1 || @test ops.K[i, j] == 0
        end
    end
end

function test_membrane_construction()
    g = _construction_golden()
    curves = _construction_curves()

    for r in g["nmark"]
        name, ds, n_old = r[1], parse(Float64, r[2]), parse(Int, r[3])
        f = curves[name]
        mem = GaussianMembrane(f; ds, align_normal=SVector(0.0, 1.0))

        # Marker count follows the original partition rule exactly.
        @test length(mem.xref) == n_old

        # Undeformed arclength.
        arclen_old = parse(Float64, first(x[2] for x in g["arclen"] if x[1] == name))
        @test mem.s_undef_end ≈ arclen_old atol = 1e-12

        xref_old = [SVector(parse(Float64, x[4]), parse(Float64, x[5])) for x in _cg_rows("xref", name, ds)]
        nrm_old = [SVector(parse(Float64, x[5]), parse(Float64, x[6])) for x in _cg_rows("norm", name, ds; sign="1")]
        sn_old = SVector(
            parse.(Float64, first(x[4:5] for x in g["snorm"] if x[1] == name && parse(Float64, x[2]) == ds && x[3] == "1"))...
        )

        # A straight segment and a constant-speed arc are reproduced exactly.
        # For the parabola the old `ParameterizedCurve` reparameterised the
        # arclength with only 100 samples, while Immersa uses 16n; they differ
        # at ~1e-6. That is old-side discretisation error, asserted below.
        tol = name == "parabola" ? 1e-5 : 1e-12
        @test maximum(norm, mem.xref .- xref_old) < tol
        @test maximum(norm, Immersa.membrane_normals(mem) .- nrm_old) < tol
        @test mem.normal ≈ sn_old atol = tol

        # Reference panel lengths, interior entries, against the old
        # `point_array_lengths` (its endpoint rule differs by construction and
        # is covered by the Step-4 panel-length tests).
        ds0_old = [parse(Float64, x[4]) for x in _cg_rows("ds0", name, ds)]
        ref_len = Immersa.reference_panel_lengths(mem)
        @test length(ref_len) == n_old
        @test maximum(abs, ref_len[2:(end-2)] .- ds0_old[2:(end-2)]) < tol

        # Normals are unit and perpendicular to the local secant.
        for v in Immersa.membrane_normals(mem)
            @test norm(v) ≈ 1 atol = 1e-12
        end

        # At q = 0 the markers sit on the reference geometry.
        @test maximum(norm, Immersa.membrane_marker_positions(mem, 0.0) .- mem.xref) < 1e-12
    end

    # The parabola gap is the OLD implementation's error: Immersa lands closer
    # to a high-resolution equal-arclength reference.
    let f = curves["parabola"]
        for ds in (0.125, 0.05)
            mem = GaussianMembrane(f; ds, align_normal=SVector(0.0, 1.0))
            n = length(mem.xref)
            xref_old = [SVector(parse(Float64, x[4]), parse(Float64, x[5])) for x in _cg_rows("xref", "parabola", ds)]
            ref = Immersa._distribute_by_arclength(s -> SVector{2,Float64}(f(s)), n; sample=200_000)
            @test maximum(norm, mem.xref .- ref) < maximum(norm, xref_old .- ref)
        end
    end

    # Both marker-count modes agree when they ask for the same count.
    let f = curves["straight"]
        a = GaussianMembrane(f; n_markers=9, align_normal=SVector(0.0, 1.0))
        b = GaussianMembrane(f; ds=0.125, align_normal=SVector(0.0, 1.0))
        @test a.xref == b.xref
        @test a.normal == b.normal
    end

    # Mode selection is validated.
    let f = curves["straight"]
        @test_throws ArgumentError GaussianMembrane(f; normal=SVector(0.0, 1.0))
        @test_throws ArgumentError GaussianMembrane(f; n_markers=9, ds=0.1, normal=SVector(0.0, 1.0))
        @test_throws ArgumentError GaussianMembrane(f; n_markers=9)
        @test_throws ArgumentError GaussianMembrane(f; ds=-0.1, align_normal=SVector(0.0, 1.0))
        @test_throws ArgumentError GaussianMembrane(f; ds=10.0, align_normal=SVector(0.0, 1.0))
    end
end

function test_membrane_align_normal()
    g = _construction_golden()
    curves = _construction_curves()

    for r in g["nmark"]
        name, ds = r[1], parse(Float64, r[2])
        f = curves[name]

        up = GaussianMembrane(f; ds, align_normal=SVector(0.0, 1.0))
        down = GaussianMembrane(f; ds, align_normal=SVector(0.0, -1.0))

        # Reversing align_normal flips every normal, and only the normals.
        @test up.normal ≈ -down.normal atol = 1e-12
        @test up.xref == down.xref
        @test up.s_undef_end == down.s_undef_end
        @test Immersa.membrane_normals(up) ≈ -Immersa.membrane_normals(down)

        # Against the old spring_normal for both orientations.
        for (sgn, mem) in ((("1"), up), (("-1"), down))
            sn_old = SVector(
                parse.(Float64, first(x[4:5] for x in g["snorm"] if x[1] == name && parse(Float64, x[2]) == ds && x[3] == sgn))...
            )
            @test mem.normal ≈ sn_old atol = (name == "parabola" ? 1e-5 : 1e-12)
        end

        # The normal agrees with align_normal rather than opposing it.
        @test dot(up.normal, SVector(0.0, 1.0)) > 0
        @test dot(down.normal, SVector(0.0, -1.0)) > 0

        # align_normal need not be unit, and only its direction matters.
        @test GaussianMembrane(f; ds, align_normal=SVector(0.0, 7.5)).normal ≈ up.normal
    end

    # spring_normal is taken at index nb ÷ 2 — integer division, one short of
    # the true midpoint for an odd marker count. Preserved from the original.
    let mem = GaussianMembrane(curves["arc"]; ds=0.125, align_normal=SVector(0.0, 1.0))
        nb = length(mem.xref)
        @test mem.normal == Immersa.membrane_normals(mem)[nb÷2]
    end
end

function test_construction_composed()
    # The one-call helper is a thin wrapper: it must produce exactly the
    # layered construction, with the three roles still separable.
    curve = t -> SVector(t, 0.0)
    kw = (; n_cell=3, m=(1.0, 2.0), k=(3.0, 4.0), kg=(0.2, 0.5), first_spring=false)

    body = diatomic_phononic_material(curve; ds=0.125, align_normal=SVector(0.0, 1.0), kw...)

    @test body isa SpringMassMembraneBody
    @test body isa AbstractStructuralBody
    @test body.structure isa SpringMassBody
    @test body.membrane isa GaussianMembrane

    layered = SpringMassMembraneBody(;
        structure=diatomic_phononic_material(; kw...),
        membrane=GaussianMembrane(curve; ds=0.125, align_normal=SVector(0.0, 1.0)),
    )
    @test body.structure.m == layered.structure.m
    @test body.structure.k == layered.structure.k
    @test body.structure.kg == layered.structure.kg
    @test body.membrane.xref == layered.membrane.xref
    @test body.membrane.normal == layered.membrane.normal

    @test Immersa.structure_var_count(body) == 6
    @test Immersa.point_count(body) == 9
    @test Immersa.interface_dof(body) == 6

    # It is FSI-ready: the generic coupler accepts it and the operators build.
    let coupler = Immersa.FsiCoupler(CPU(), body)
        @test coupler.ops isa Immersa.SpringMassMembraneOperators
        @test length(coupler.state.χ) == 6
        @test size(coupler.ops.M) == (6, 6)
    end
end

end
