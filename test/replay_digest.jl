using DotsSim
using SHA

config = default_config(
    n_dots=48, n_food=20, moving_food=true, lava=true, death=true,
    predation=true, max_ticks=30,
)
result = run_headless(config; seed=8675309, generations=3)
state = join(
    (
        string(
            dot.birth_id, ',', dot.pos[1], ',', dot.pos[2], ',', dot.energy, ',',
            dot.age, ',', dot.alive, ',', dot.fitness, ',', dot.food_eaten, ',',
            dot.kills, ',', dot.cause,
        ) for dot in result.world.dots
    ),
    ';',
)
println(bytes2hex(sha256(state)))
