module Figures

using LinearAlgebra
using Statistics

export projection

"""Create a descriptive two-dimensional projection with Makie.

Makie is intentionally optional here. It is never loaded by the simulation,
Arrow export, or PyTorch training environments.
"""
function projection(x::AbstractMatrix, output::AbstractString; color=nothing, title="embedding projection")
    try
        @eval using Makie
    catch e
        error("figure generation requires the root visualization environment with Makie: $(sprint(showerror,e))")
    end
    xx=Float64.(x); centered=xx .- mean(xx,dims=1); u=svd(centered;full=false).U
    coords=centered * svd(centered;full=false).V[:,1:min(2,size(xx,2))]
    fig=Makie.Figure(size=(900,700)); ax=Makie.Axis(fig[1,1],title=title,xlabel="PC1",ylabel="PC2")
    Makie.scatter!(ax,coords[:,1],size(coords,2)>1 ? coords[:,2] : zeros(size(coords,1)); color=color)
    Makie.save(output,fig); output
end

end
