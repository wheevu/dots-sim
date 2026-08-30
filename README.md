# dots-sim

Tiny neural networks evolve inside increasingly questionable environments.

<p align="center">
  <img src="experiments/evidence/evolution.gif" width="82%" alt="Dots evolving across generations">
</p>

The dots have eight sensors, six actions, a fixed hidden layer, energy, mutable traits, and no backprop.
Selection is the optimizer.
Then the experiments get worse.

<table>
  <tr>
    <td><img src="experiments/evidence/ecology.png" alt="Ecology experiment"></td>
    <td><img src="experiments/evidence/society.png" alt="Society experiment"></td>
  </tr>
  <tr>
    <td><img src="experiments/evidence/death.png" alt="Death experiment"></td>
    <td><img src="experiments/evidence/language.png" alt="Language experiment"></td>
  </tr>
</table>

## The escalation

- Food, moving food, lava, and reproduction
- Predation and resource competition
- Cooperation, robbery, deception, and punishment
- Aging, death, corpses, and cannibalism
- Two hidden states and continuous broadcasts

Julia owns simulation and experiment semantics.
Python is limited to representation models and checkpoints.
Seeds, protocol IDs, hashes, and recorded evidence keep the experiments inspectable.

[Run the experiments and read the correctness contracts](GUIDE.md).

- [Architecture](docs/ARCHITECTURE.md)
- [Trajectory schema](docs/trajectory-schema.md)
- [Representation learning](docs/representation-learning.md)
