# viz/theme.jl
# Shared pastel & soft palette for dots-sim visuals.
# Include from any script that uses Makie: include("theme.jl") (adjust path).
using Makie

const DOTS_BG       = RGBf(0.984, 0.969, 0.941)  # #FBF7F0 soft cream
const DOTS_AX_BG    = RGBf(0.992, 0.980, 0.961)  # #FCFAF5
const DOTS_INK      = RGBf(0.360, 0.340, 0.320)  # slate text
const DOTS_FOOD     = RGBf(0.659, 0.831, 0.659)  # green berry
const DOTS_LAVA_GLOW = RGBf(1.000, 0.620, 0.502) # soft coral glow
const DOTS_LAVA_CORE = RGBf(0.937, 0.435, 0.424) # lava core
const DOTS_DOT_LO   = RGBf(0.965, 0.651, 0.694)  # coral (hungry)
const DOTS_DOT_HI   = RGBf(0.561, 0.851, 0.714)  # mint (full)
const DOTS_TRAIT = (
    speed      = RGBf(0.910, 0.522, 0.420),  # tomato
    vision     = RGBf(0.498, 0.749, 0.608),  # mint
    metabolism = RGBf(0.910, 0.725, 0.420),  # amber
    aggression = RGBf(0.690, 0.561, 0.851),  # violet
)

# Lerp coral (low energy) -> mint (high energy). Clamped to [0,1].
function dots_energy_color(en, start_en)
    t = clamp(en / start_en, 0.0, 1.0)
    return RGBf(
        DOTS_DOT_LO.r + (DOTS_DOT_HI.r - DOTS_DOT_LO.r) * t,
        DOTS_DOT_LO.g + (DOTS_DOT_HI.g - DOTS_DOT_LO.g) * t,
        DOTS_DOT_LO.b + (DOTS_DOT_HI.b - DOTS_DOT_LO.b) * t,
    )
end
