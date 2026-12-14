# Particles in a box

A 2D toy simulation of particles in a box, written for Fundamentals of Scientific Computing at IIT Hyderabad.

## What was the task?

The given project ([UG_Project.pdf](UG_Project.pdf)) asks for a small-scale, toy simulator, not full molecular dynamics:

- arrays for the positions and velocities of N particles in a square box,
- reflection from the walls,
- a spring force between pairs of particles with a preferred spacing and a cutoff distance,
- a time-stepping loop built on Newton's laws,
- a kinetic energy plot, and a check of how well the energy behaves,
- a smoother update recipe (velocity Verlet), and vectorised forces as a bonus.

On top of this I added elastic collisions between particles, treated as hard discs, and an animation made with Manim.

## Two implementations I did

| | `basic/projanim_basic.py` | `optimised/projanim_optimised.py` |
|---|---|---|
| Idea | a first, direct implementation | the improvements suggested in the brief |
| Pair forces | double Python loop over every pair | NumPy broadcasting over all pairs at once |
| Time step | Euler step: update velocity, then position | velocity Verlet: half kick, move, new forces, half kick |
| Size | N = 10 particles, 200 steps | N = 20 particles, 1000 steps |

Both files use the same structure: `particles_reflect` (collisions), `walls_reflect`, a pair-force function, a step function, `kinetic_energy` and `potential_energy`. Each runs its simulation, saves an energy plot, and defines an `Animation` scene that replays the stored run. The random seed is fixed at 0, so the plots and animations below come from the same run every time.

## Results

Kinetic, potential and total energy over one run:

![Energy, basic version](results/energy_basic.png)

![Energy, optimised version](results/energy_optimised.png)

Animations of the same two runs:

![Animation, basic version](results/animation_basic.gif)

![Animation, optimised version](results/animation_optimised.gif)

## Run

```
pip install -r requirements.txt
manim -ql --format gif basic/projanim_basic.py Animation
manim -ql --format gif optimised/projanim_optimised.py Animation
```

Each script also saves `energy_basic.png` or `energy_optimised.png` in the folder it is run from. At these parameters (k = 1, small particles) the springs are weak, so the system behaves mostly like hard discs in a box.