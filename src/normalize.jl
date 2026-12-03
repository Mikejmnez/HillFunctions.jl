"""
    _bilinear_norm(v, fac)
    _bilinear_norm(::Type{Even}, v)
    _bilinear_norm(::Type{Odd}, v)

Unconjugated (bilinear) norm of a coefficient vector `v`:
`fac * v[1]^2 + sum(v[2:end] .^ 2)`. The symmetry methods use `fac = 2` for `Even`
and `fac = 1` for `Odd`. A column normalized by `_mathieu_normalize!` has norm 1.
"""
_bilinear_norm(v::AbstractVector, fac) =
    fac * (v[1] * v[1]) + sum(x -> x * x, @view v[2:end])
_bilinear_norm(::Type{Even}, v::AbstractVector) = _bilinear_norm(v, 2)
_bilinear_norm(::Type{Odd}, v::AbstractVector) = _bilinear_norm(v, 1)

function _anorm_bilinear_cols!(V::AbstractMatrix, fac)
    for j in axes(V, 2)
        v = @view V[:, j]
        v ./= sqrt(_bilinear_norm(v, fac))
    end
    return V
end

function _mathieu_normalize!(::Type{Even}, V::AbstractMatrix)
    T = eltype(V)
    sqrt2 = sqrt(real(T(2)))
    V[1, :] ./= sqrt2
    _anorm_bilinear_cols!(V, T(2))
    return V
end

function _mathieu_normalize!(::Type{Odd}, V::AbstractMatrix)
    T = eltype(V)
    _anorm_bilinear_cols!(V, T(1))
    return V
end
