# HillFunctions

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://Mikejmnez.github.io/HillFunctions.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://Mikejmnez.github.io/HillFunctions.jl/dev/)
[![Build Status](https://github.com/Mikejmnez/HillFunctions.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Mikejmnez/HillFunctions.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/Mikejmnez/HillFunctions.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/Mikejmnez/HillFunctions.jl)
[![Format](https://github.com/Mikejmnez/HillFunctions.jl/actions/workflows/format.yml/badge.svg?branch=main)](https://github.com/Mikejmnez/HillFunctions.jl/actions/workflows/format.yml?query=branch%3Amain)
[![Documentation](https://github.com/Mikejmnez/HillFunctions.jl/actions/workflows/Documentation.yml/badge.svg?branch=main)](https://github.com/Mikejmnez/HillFunctions.jl/actions/workflows/Documentation.yml?query=branch%3Amain)
[![Aqua QA](https://juliatesting.github.io/Aqua.jl/dev/assets/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)


Computes the eigenvalues and eigenfunctions of a type of Hill's equation studied by Strutt M (1948). The even eigenvalue problem is determined by

$$\frac{d^2\phi_{2n}}{dy^2} + \left[a_{2n} - 2qU(2y)\right]\phi_{2n} = 0$$

subject to periodic boundary conditions

$$\left.\frac{d\phi_{2n}}{dy}\right|_{y=0} = \left.\frac{\phi_{2n}}{dy}\right|_{y=\pi} = 0$$

and the odd eigenvalue problem is determined by

$$\frac{d^2\phi_{2n+2}}{dy^2} + \left[b_{2n+2} - 2qU(2y)\right]\phi_{2n+2}$$

subjet to the boundary conditions

$$\left.\phi_{2n+2}\right|_{y=0} = \left.\phi_{2n+2}\right|_{y=\pi} = 0$$

The domain is $y\in[0, \pi)$, the function $U(2y)$ is an integrable and periodic, and $q$ is a purely imaginary parameter.

## Why this library: BigFloat Precision at arbitrary large |q|
The class of Hill's eigenvalue problem belongs to the general class of Boundary Value Problems (BVP) of Differential Equations (DEs) with periodic coefficients. The simplest case is that of Mathieu's Equation:

$$\frac{d^2\phi_{2n}}{dy^2} + \left[a_{2n} - 2q\cos(2y)\right]\phi_{2n} = 0$$

where $q$ is the canonical parameter and $a_{2n}(q)$ is the eigenvalue associated with each eigenfunction. What makes this library special is that the $q-$ parameter may be (purely) imaginary. As a result of this, the resulting linear differential equation becomes `non-Hermitian` and, in many cases, the eigenvectors become near-degenerate (infinite) and the spectra experiences `Exceptional Points (EPs)`. In order to retain accuracy at arbitrary large imaginary $q$ values, this library makes use of `BigFloat` precision when computing the (truncated) eigenspectra.

### Why written in Julia?

The code to solve the eigenvalue problem was originally written in Python. The Python source code can be found in the [Hills-Eigenvalues](https://github.com/Mikejmnez/Hills-Eigenvalues) repository. We migrated the code to Julia since it supports `BigFloat` precision, something that is unavailable in Python. The equations and formulas used to compute the matrix construction, eigenvector normalization, and eigenfunction computation (and mappings) can be found in our Journal of Fluid Mechanics Paper:

Jiménez-Urias, M. A., &amp; Haine, T. W. N. (2023). On the non-self-adjoint and multiscale character of passive scalar mixing under laminar advection. Journal of Fluid Mechanics, 973, A44. https://doi.org/10.1017/jfm.2023.748.

All computations in the paper above were done with the original Python repository. We found in the original Python code that eigenspectra at `|q|>1000` presented large innacuracies. In `Julia`, `BigFloat` precision extends the range by an order of magnitude in `|q|`.

## Usage
```julia
using HillFunctions

Ny = 100
y = range(0, π; length=Ny+1)[1:end-1]
q = Complex{BigFloat}(0, 1) # BigFloat precision (purely imaginary)

Soln = solve(q, y, Neumann(), cos.(y));

# get the even eigefunctions and eigenvalues
an, Φe = Soln.an, Soln.Φe;

an[1]
# 0.5724138998682218055951811674462971267781146690185241832839447692302499312121972 + 0.001887899618221751639373053050028214746073759935266849171191908846350108364841184im
```

