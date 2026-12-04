#!/usr/bin/env julia

import Pkg
Pkg.activate("format"; shared = true)
Pkg.instantiate()

using JuliaFormatter

format(".", verbose = false)
