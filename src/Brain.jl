# src/Brain.jl
# A microscopic feed-forward neural network.
# sensors (IN) -> tanh -> hidden (HID) -> tanh -> actions (OUT)
# No backprop. No training. Mutation is the only teacher.

struct Brain{T<:AbstractFloat, IN, HID, OUT}
    w1::SMatrix{HID, IN, T}
    b1::SVector{HID, T}
    w2::SMatrix{OUT, HID, T}
    b2::SVector{OUT, T}
end

# Random initialization. Small weights so newborns are roughly inert.
function random_brain(rng::AbstractRNG, ::Type{T}=T_DEFAULT) where T
    IN  = IN_SENSORS
    HID = HID_DEFAULT
    OUT = OUT_ACTIONS
    Brain{T, IN, HID, OUT}(
        SMatrix{HID, IN, T}(randn(rng, T, HID*IN) .* T(0.5)),
        SVector{HID, T}(zeros(T, HID)),
        SMatrix{OUT, HID, T}(randn(rng, T, OUT*HID) .* T(0.5)),
        SVector{OUT, T}(zeros(T, OUT)),
    )
end

# Forward pass. Returns action vector in [-1, 1].
@inline function think(brain::Brain{T, IN, HID, OUT},
                       sensors::SVector{IN, T}) where {T, IN, HID, OUT}
    hidden  = tanh.(brain.w1 * sensors .+ brain.b1)
    actions = tanh.(brain.w2 * hidden  .+ brain.b2)
    return actions
end

# Mutate: each parameter is independently perturbed by Gaussian noise
# with probability `evo.weight_rate`. Returns a brand new Brain.
function mutate(rng::AbstractRNG, b::Brain{T, IN, HID, OUT};
               evo::EvoParams{T}=EvoParams(T)) where {T, IN, HID, OUT}
    function perturb(v::AbstractArray{T})
        out = similar(v, T)
        @inbounds for i in eachindex(v)
            out[i] = if rand(rng) < evo.weight_rate
                v[i] + randn(rng, T) * evo.weight_scale
            else
                v[i]
            end
        end
        return out
    end
    w1 = SMatrix{HID, IN, T}(perturb(b.w1))
    w2 = SMatrix{OUT, HID, T}(perturb(b.w2))
    b1 = SVector{HID, T}(perturb(b.b1))
    b2 = SVector{OUT, T}(perturb(b.b2))
    return Brain{T, IN, HID, OUT}(w1, b1, w2, b2)
end

# Total number of free parameters. Used for diversity statistics.
nparams(b::Brain) = length(b.w1) + length(b.b1) + length(b.w2) + length(b.b2)
