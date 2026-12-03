
function _anorm_bilinear_cols!(V::AbstractMatrix, fac)
    for j in axes(V, 2)
        v = @view V[:, j]
        nrm = fac * (v[1] * v[1]) + sum(x -> x * x, @view v[2:end])
        v ./= sqrt(nrm)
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
