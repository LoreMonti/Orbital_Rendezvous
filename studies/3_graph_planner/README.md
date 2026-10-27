# Part 3 — A graph of exact manoeuvres as a map

Part 3 of [Orbital Rendezvous](../../README.md). [Part 2](../2_oriented_port/README.md)
found that docking through the port is a problem of finding the way round the
station, not of flying it: model-free reinforcement learning stops at a median
of 118 of 200, while searches dock 195 to 198 times, at the price of a value
written by hand or minutes of computing per flight. This part computes the way
instead, from the structure of the problem: the Clohessy-Wiltshire dynamics
are linear and solved in closed form, so the exact manoeuvre between two
points is known, and a graph of such manoeuvres gives every cheapest way in.

![The graph as a map](assets/graph_map.png)

*The graph's nodes (grey), and the cheapest way in from two starts (blue,
along the real arcs of the transfers). From behind the station the shortest
path goes round the left side; nobody wrote that.*

**Key results**, on the 200 starts of Part 2, never seen:

- the graph pilot docks **198 of 200**, **47 of 47 from behind the station**,
  with no teacher and no way written by hand, on **1.11 m/s**, within the
  classical procedure's 1.06–1.23, in about 10 ms per decision; the 200
  flights take under half a minute on a laptop, where Go-Explore needed about
  4 hours for 198;
- flying on a **Kalman estimate** from a sensor off by up to 5 % of the
  range, it docks **200 of 200**, and **192** with thrust errors of 10 % and
  3° on top, where the classical procedure docks 190 and 169; with thrust
  errors alone, 198, where the plan found once by Go-Explore and flown
  without replanning docked 9;
- distilled by imitation with DART, on 12 000 of the pilot's flights, into
  **four networks flown as one**, it docks **197 of 200**, one fewer than its
  teacher, **44 of 47 from behind the station** where model-free
  reinforcement learning from scratch docked 1 to 4, on **0.93 m/s**, less
  than the teacher and the procedure; 188 on the noisiest estimate with
  thrust errors. The way round the station, which nobody wrote, learned by
  networks that decide in about a millisecond.

## Contents

1. [Physics](#physics)
2. [Method](#method)
3. [Baselines](#baselines)
4. [Results](#results)
5. [Discussion and limitations](#discussion-and-limitations)
6. [Getting started](#getting-started)
7. [Layout](#layout)
8. [Tests](#tests)
9. [Roadmap](#roadmap)
10. [References](#references)

## Physics

Between two points $`\mathbf{p}_i`$ and $`\mathbf{p}_j`$, in a time of flight
$`T`$, the state transition matrix of the Clohessy-Wiltshire equations, split
into position and velocity blocks, gives the departure velocity in closed form,

```math
\mathbf{v}_0^{+} = \Phi_{rv}^{-1}(T)\,\big(\mathbf{p}_j - \Phi_{rr}(T)\,\mathbf{p}_i\big),
\qquad
\Delta\mathbf{v}_1 = \mathbf{v}_0^{+} - \mathbf{v}_0,
\qquad
\Delta\mathbf{v}_2 = -\big(\Phi_{vr}(T)\,\mathbf{p}_i + \Phi_{vv}(T)\,\mathbf{v}_0^{+}\big)
```

the two-impulse transfer of Part 1, now between any two points. Its arc is
known at every instant, $`\mathbf{r}(t) = \Phi_{rr}(t)\,\mathbf{p}_i + \Phi_{rv}(t)\,\mathbf{v}_0^{+}`$,
so whether it crosses the keep-out sphere outside the cone can be checked
before it is flown. Impulses are an idealisation of the thruster, at most
$`a_\text{max} = u_\text{max}/m = 2\ \text{mm/s}^2`$: an impulse of 0.2 m/s
takes 100 s to give.

## Method

**1. Nodes.** 201 points round the station: rings at 25 to 200 m every 15°,
and inside the keep-out sphere only the approach cone; the port is the origin.

**2. Edges.** The exact transfer between nodes at most 60 m apart, for times of
flight of 200, 400 and 800 s, kept only if its arc is legal, sampled at 30
points, and if each impulse can be given in a quarter of the flight,

```math
|\Delta\mathbf{v}_{1,2}| \le \min\big(0.3\ \text{m/s},\ \tfrac14\,a_\text{max}\,T\big)
```

6732 edges. The graph is built in under a second.

**3. The cheapest way in.** Dijkstra from the port, on the cost
$`c_{ij} = |\Delta\mathbf{v}_1| + |\Delta\mathbf{v}_2| + \lambda T`$ with
$`\lambda = 0.001`$ m/s per s. Every node reaches the port; from behind the
station the cheapest way goes round one side, and the side comes out of the
shortest path. Along it, each node gets a value in the units of the reward,
$`V(\mathbf{p}) = \gamma^{T_\text{tot}/\Delta t}\cdot 100 - w_f\,\Delta v_\text{tot}`$.

**4. The graph as a map** (`GraphPilot`). From its start the chaser picks the
node it can best reach, and the graph's cheapest way from there. Each leg is
the exact transfer from the state where it begins to its node, in the graph's
time of flight, and a sampling MPC with a horizon of 100 s tracks it: its value
beyond the horizon is the distance to where the arc is at that instant,

```math
V(\mathbf{s}_{k+H}) = -w\,\big|\mathbf{r}_{k+H} - \mathbf{r}_\text{ref}(t_{k+H} - t_0)\big|,
\qquad
\mathbf{r}_\text{ref}(t) = \Phi_{rr}(t)\,\mathbf{p}_0 + \Phi_{rv}(t)\,\mathbf{v}_0^{+},
```

with $`w = 0.2`$ per metre and $`t_0`$ the start of the leg; within 5 m of the
node the next leg begins, from the state the chaser is in. The arc is mostly a
free coast, so tracking it costs little more than its two impulses. Inside
the cone the MPC flies the descent, valued by the glide
slope of the task, $`v(r) = v_d + r/\tau`$, which takes
$`t(r) = \tau\,\ln(1 + r/(v_d\,\tau))`$. If the chaser makes no progress for 60
steps, or drifts away from its target, the way is planned again from where it
is, or strays more than 20 m from its arc. The MPC plans inside margins on
every limit of the task: a docking speed of 80 % of the true one, a cone of
10° instead of 15°, a keep-out sphere of 21 m instead of 20; the rule that
judges the flight is the true one.

**Why the arc and not the node.** The MPC first flew towards the node itself,
its value $`-w\,|\mathbf{r}_{k+H} - \mathbf{p}_j|`$. Its horizon, 100 s, is
shorter than the legs, 200 to 800 s, so it could not see the free arc: it flew
nearly straight at each node, against the Coriolis drift, and spent 1.75 m/s
where the graph's way promised about 1.0. Lowering $`\lambda`$ made the way
cheaper, not the flight:

| $`\lambda`$ (m/s per s) | the graph's way | flown, to the node | docked |
| --- | --- | --- | --- |
| 0 | 0.64 m/s, 4200 s | 1.79 m/s | 158 |
| 0.0001 | 0.75 m/s, 2200 s | 1.78 m/s | 147 |
| 0.0003 | 0.89 m/s, 1600 s | 1.80 m/s | 191 |
| 0.001 | 1.00 m/s, 1400 s | 1.75 m/s | 195 |

(with small $`\lambda`$ the ways outlast the 3000 s of a flight). A smaller
weight on the distance, $`w = 0.02`$, did save fuel, 1.01 m/s, but docked 41:
the chaser arrived too late. Tracking the arc gives both, 198 on 1.05 m/s, in
1460 s: the flight now keeps the graph's times, and it spends less than the
way's 1.0 m/s promised because each leg starts from the chaser's velocity,
not from rest at the node.

![Flying at each node against tracking the arcs](assets/arcs_vs_nodes.png)

*One start, 110 m behind the station. The two pilots follow nearly the same
path (left); flying at each node, the MPC fires all the way (middle, orange),
tracking the arcs it fires in bursts and coasts between them (blue), and
spends 1.04 m/s instead of 1.77 (right), in 1540 s instead of 1010.*

**5. A network that flies like the pilot** (`planning/distill.py`). The graph
pilot flies 12 000 training starts; every step records the observation and the
pilot's command as a label, while the thrust actually applied carries noise
(DART: 0.1 of full thrust beyond 40 m, 0.02 within), so that the chaser drifts
off the way and the pilot, who replans, shows how to come back. A network with
two heads, as in Step 20, learns from it: a mode, straight in or round either
side, read from the side of the way's node furthest round and chosen once,
and a thrust that sees the mode, with steps within 20 m weighted ten times.
The student kept is the one that docks most often on validation starts.
For this the graph keeps its arcs 5° inside the cone and, inside the keep-out
sphere, under the glide slope $`|\mathbf{v}| \le v_d + r/\tau`$ with
$`\tau = 400`$ s, so that the way in is slow where the corridor is narrow. On
the rim itself the student, a couple of degrees off, entered the sphere outside
the cone 62 times in 200; along one fast arc down the axis it could not hold
the cone from the front.

The pilot that tracks the graph's arcs (block 4) is harder to imitate than the
one that flew at its nodes: what it commands depends on the arc of the leg in
flight as well as on the state. Its students therefore have **512 units per
layer** instead of 256; the average of their weights over the last steps of
the optimiser,
$`\bar{\mathbf{w}} \leftarrow 0.999\,\bar{\mathbf{w}} + 0.001\,\mathbf{w}`$, is
the student flown, and the one kept is the best on **300 validation starts**,
evaluated at each of the last 15 epochs. Four students, of four training
seeds on the same flights, are then flown **as one** (`StudentEnsemble`):
the mode is the most probable on average, chosen once, and the thrust the
mean of the four thrusts in that mode. The four are trained side by side, one
process each, in about 25 minutes.

**6. Navigation.** Up to here the pilot read the true state. A real chaser
measures its position relative to the target, with a lidar or a camera, and
estimates its velocity (`core/navigation.py`). The sensor measures the
position every step with an error that grows with the range,

```math
\mathbf{z}_k = \mathbf{r}_k + \boldsymbol{\varepsilon}_k,
\qquad
\boldsymbol{\varepsilon}_k \sim \mathcal{N}\big(0,\ \sigma_k^2 I\big),
\qquad
\sigma_k = \max\big(\sigma_0,\ \kappa\,|\mathbf{r}_k|\big),
```

with $`\sigma_0 = 2`$ cm, and a Kalman filter on the exact step, the thrust
commanded known, estimates the state:

```math
\hat{\mathbf{s}}^-_{k+1} = \Phi\,\hat{\mathbf{s}}_k + \Gamma\,\mathbf{u}_k,
\qquad
P^-_{k+1} = \Phi P_k \Phi^\top + Q,
```

```math
K = P^- H^\top \big(H P^- H^\top + \sigma_k^2 I\big)^{-1},
\qquad
\hat{\mathbf{s}} = \hat{\mathbf{s}}^- + K\big(\mathbf{z} - H\hat{\mathbf{s}}^-\big),
\qquad
H = [\,I_2\ \ 0\,].
```

$`Q`$ is the uncertainty of the thrust applied, 10 % of the command when thrust
errors are on, and the filter starts from the first measurement with its
velocity unknown to 0.05 m/s. The controller sees the estimate; the physics
and the rule see the true state. At $`\kappa = 5\ \%`$ the sensor is off by
1 m at the rim of the sphere, where the cone, less the graph's margin, is
1.7 m wide either side of the axis.

**What did not work first: the graph as the planner's value.** The design
began with the graph's value at the end of the MPC's horizon, as in Step 26.
It did not dock once, in four forms, each failing for a measured reason:

| form | where the chaser stopped | why |
| --- | --- | --- |
| value of impulsive transfers, horizon 200 s | 8–10 m from the port | an impulsive stop at the port promised an easy docking later, and the planner, replanning each step, put it off |
| impulses limited by the thruster, nearly continuous times | 10 m from the port | from anywhere near the port the end of the horizon was the same, so progress now paid nothing |
| without the port as a target, glide-slope value in the cone | out to 10–14 m | the value near the port no longer grew towards it |
| the same, horizon 100 s | 6 of 6 docked from 2–10 m; from behind, parked on a node 80 m out | impulsive values and a weak continuous thruster disagree between nodes |

Used as a value, the graph promised what the thruster cannot do; used as a
map, it decides only where to go, and the MPC only how to reach the next
point, which it does well.

## Baselines

The V-bar procedure of Part 2, and every method of Part 2 on the same 200
starts: model-free reinforcement learning, the sampling planner with a written
or a learned value, Go-Explore.

## Results

![The graph pilot and its students round the station](assets/port.gif)

*From behind the station, 110 m out: the graph pilot, which uses no neural
network (left), and the four networks distilled from it, flown as one
(right). Both go round the same side and enter by the cone; the pilot docks
on 1.04 m/s, the networks on 0.86 m/s.*

On the 200 unseen starts:

| method | how it knows the way | docked | from behind | $`\Delta v`$ | time | computing |
| --- | --- | --- | --- | --- | --- | --- |
| V-bar procedure | written by hand | 200 | 47 / 47 | 1.06–1.23 m/s | 1400–1775 s | — |
| **graph pilot** | **graph of exact manoeuvres** | **198** | **47 / 47** | **1.11 m/s** | 1525 s | **8 ms per decision** |
| graph pilot, on the true corridor | the same | 198 | 47 / 47 | 1.05 m/s | 1460 s | 9 ms per decision |
| graph pilot, flying straight at each node | the same | 195 | 47 / 47 | 1.75 m/s | 1050 s | 10 ms per decision |
| **four students flown as one** | **imitation of the graph pilot** | **197** | **44 / 47** | **0.93 m/s** | 1500 s | about 1 ms per decision |
| one student, four seeds | the same | 167–185 | 30–42 / 47 | 0.96–0.99 m/s | 1470 s | under 1 ms per decision |
| one student of the pilot flying at the nodes, two seeds | the same | 173–180 | 39–40 / 47 | 1.40–1.43 m/s | 1020 s | under 1 ms per decision |
| Go-Explore as a planner | search from saved states | 198 | 46 / 47 | 1.88 m/s | 2035 s | 5.4 min per flight |
| planner, value written by hand | search + geometry by hand | 195 | 45 / 47 | 1.13 m/s | 1260 s | 0.1 s per decision |
| RL from scratch, median of six seeds | trial and error | 118 | 1–4 / 47 | — | — | — |

On the true corridor a second seed of the MPC gives 198 on 1.06 m/s. The two
failures are timeouts, from 190 m out near 90°, that reached the mouth of the
cone too late.

How the student got there, one change at a time (the first five from the
pilot flying at the nodes, the rest from the pilot tracking the arcs; each
row of several seeds is their median):

| student | flights | docked | 0–45° | 45–90° | 90–135° | 135–180° |
| --- | --- | --- | --- | --- | --- | --- |
| teacher on the rim of the cone | 4000 | 126 | 31 / 41 | 27 / 56 | 40 / 56 | 28 / 47 |
| arcs 5° inside the cone | 4000 | 133 | 15 / 41 | 29 / 56 | 46 / 56 | 43 / 47 |
| and under the glide slope inside the sphere | 4000 | 136 | 31 / 41 | 42 / 56 | 29 / 56 | 34 / 47 |
| the same teacher, three times the flights, seed 0 | 12 000 | **180** | 37 / 41 | 53 / 56 | 51 / 56 | 39 / 47 |
| the same, seed 1 | 12 000 | **173** | 34 / 41 | 47 / 56 | 52 / 56 | 40 / 47 |
| the same flights, four seeds, weights averaged | 12 000 | 177 | | | | |
| the pilot tracking the arcs, 256 units, two seeds | 12 000 | 188 and 144 | | | | |
| the same, four seeds, weights averaged | 12 000 | 157 | | | | |
| **512 units, four seeds** | 12 000 | **179** | | | | |
| **the four flown as one** | 12 000 | **197** | **41 / 41** | **56 / 56** | **56 / 56** | **44 / 47** |

Changes to the teacher moved the failures between directions and left the
total near 130; three times the flights moved it to 173–180. The pilot
tracking the arcs gave students of 188 and 144 on two seeds, and the gap was
not noise in the choice of epoch: scored every epoch on 300 validation
starts, a student moves by about five from one epoch to the next, while
seeds land 20 apart, and with 256 units the median of four was 157, below
the old teacher's 177 by the same protocol. With 512 units the median rose
to 179 to 186 on two sets of four seeds, and flown together the four dock
197. The failures left are keep-out violations. Every student spends less
than its teacher, 0.93–0.99 against 1.11 m/s.

With a thrust error of 10 % in magnitude and 3° in direction on every step:

| method | docked |
| --- | --- |
| graph pilot | **198 / 200**, 1.12 m/s |
| graph pilot, on the true corridor | 198 / 200, 1.06 m/s |
| graph pilot flying at the nodes, planning with a margin of 80 % on the docking speed | 198 / 200 |
| four students flown as one | **195 / 200**, 0.93 m/s |
| one student, four seeds | 170–187 / 200 |
| one student of the pilot flying at the nodes, two seeds | 175 and 178 / 200 |
| graph pilot flying at the nodes, planning at the docking speed itself | 130 / 200, 69 crashes at the port |
| Go-Explore's plan flown open loop | 9 / 200 |

Flying at the nodes, the five failures without errors were keep-out
violations; tracking the arcs, there are none.

On a navigation estimate, with the sensor off by $`\kappa`$ of the range
(`scripts/navigation_eval.py`), against the V-bar procedure on the same
estimates:

| $`\kappa`$ | graph pilot | V-bar | graph pilot, thrust errors | V-bar, thrust errors |
| --- | --- | --- | --- | --- |
| 0 (2 cm) | 200, 1.12 m/s | 200, 1.06 m/s | 200, 1.14 m/s | 200, 1.06 m/s |
| 1 % | 200, 1.16 m/s | 200, 1.06 m/s | 200, 1.17 m/s | 200, 1.04 m/s |
| 2 % | 200, 1.21 m/s | 200, 1.05 m/s | 200, 1.21 m/s | 200, 1.04 m/s |
| 3 % | 200, 1.25 m/s | 200, 1.06 m/s | 198, 1.26 m/s | 195, 1.04 m/s |
| 5 % | **200**, 1.34 m/s | 190, 1.07 m/s | **192**, 1.35 m/s | 169, 1.05 m/s |

![Dockings and fuel against the navigation error](assets/navigation.png)

*Left: dockings as the sensor's error grows; dashed, with thrust errors too.
Right: the median fuel of the dockings.*

The students fly on the same estimates, the observation built from the
estimated state:

| $`\kappa`$ | four students flown as one | one student, four seeds | four as one, thrust errors | one, thrust errors |
| --- | --- | --- | --- | --- |
| 1 % | **197** | 171–190 | — | — |
| 5 % | **191** | 156–183 | **188** | 139–168 |

Flown as one, the four lose six dockings between a perfect state and a
sensor off by 5 % with thrust errors on top; alone, each loses 15 to 37. The
average of four networks smooths the errors of each.

The estimate is off by a median of 2 to 19 cm inside the sphere. The first
pilot to fly on it planned on the true corridor, and it was the weaker of
the two: with thrust errors, 187 at 1 % and 178 at 2 %, against the
procedure's 200, and 151 at 5 %. All its failures were keep-out violations,
in three places: in the last metre at the port, where the cone is 0.3 m
wide either side; on the rim of the cone at 20 m; and beside the sphere, at
70–80° from the axis, on the way round. Planned on the true corridor, the
chaser skimmed its edges; the procedure, sliding down the axis, never comes
near them. The margins of block 4 on the cone and the sphere took the
violations at 2 % from 22 to none, for 0.06 m/s more without errors. Before the cone margin and
the glide slope of the distillation (above), the pilot flying at the nodes
docked 198, and 199 with errors; slowing its way in cost it three dockings and
made it something a network could learn.

## Discussion and limitations

**What it shows.** The corridor that model-free reinforcement learning could
not learn is solved by computing, from the dynamics, the exact manoeuvres
between points and the cheapest way through them. No way is written by hand:
the side round the station comes out of a shortest path. Flown as a map by a
short-horizon MPC that replans, it is reliable, robust to thrust errors and
to a noisy estimate of its state, fast enough for a flight computer, and,
once the MPC tracks the graph's arcs instead of flying straight at its
nodes, as economical as the classical procedure.

**Where learning comes in.** Blocks 1 to 4 are planning and control: a graph,
a shortest path, an MPC. Block 5 brings learning back where it can work: the
pilot can be asked what to do from any state, as the teacher of Step 20 could,
and its students learn the way round the station, 44 of 47 from behind,
with no way written by hand anywhere. Four of them flown as one dock 197 of
200, one fewer than their teacher, where Step 20's student docked 596 of 600
from a hand-written plan. Three things mattered, each measured: the amount
of data, for the pilot flying at the nodes; the width of the network, for
the pilot tracking the arcs, whose commands are a harder function to learn;
and flying several students as one, since seeds converge to students 20
dockings apart. Changes to the teacher's way moved the failures between
directions, and the choice of the epoch to keep moved the result by a few.

**Where the fuel went.** Flying straight at each node the pilot spent
1.75 m/s against 1.06–1.23 for the procedure. The cost of time in the graph
was the obvious suspect, and it was not: the graph's way promised 0.64 to
1.0 m/s, depending on $`\lambda`$, and the flight spent 1.75–1.80 whatever
it. A short horizon cannot see a free arc of several minutes; given the arc
as its target in time, the same MPC flies it on 1.05 m/s, and 1.11 inside the
margins of the corridor. It is slower, 1525 s against 1050. Its students
spend less still, 0.93 m/s: imitating the commands smooths them.

**Where the procedure is still better.** On a noisy estimate the pilot pays
in fuel, 1.12 to 1.34 m/s as the error grows, where the procedure's stays at
1.05: the MPC corrects every error it sees, the procedure's LQR on the axis
lets small ones be. The procedure was not given margins; it fails only at
3–5 %, and probably would gain from them as the pilot did.

**What is left out.** Impulses between nodes are an idealisation: the
thruster gives each one over tens of seconds, and the MPC, tracking the arc,
absorbs the difference. The navigation errors are white and the filter's
model exact, so the filter is as good as it can be; a real sensor has biases
and a real filter an imperfect model. The model is planar, linear and
deterministic, on a circular orbit, as in Parts 1 and 2.

**Where it is not novel.** Sampling-based planning on CWH dynamics with
two-impulse steering is the line of Starek, Pavone and co-authors [13]. What
this part adds is the use of such a graph as a map for a short-horizon
sampling MPC on a weak continuous thruster, the measured reasons why using it
as the MPC's value fails, and the comparison on one task with model-free
reinforcement learning, learned values and Go-Explore.

## Getting started

Install as in [Part 1](../1_free_docking/README.md#installation), and run from
the root of the repository.

| script | what it does |
| --- | --- |
| `graph_eval.py` | the graph pilot on the 200 unseen starts, with optional thrust errors; adds a row to `assets/graph_pilot.json` |
| `graph_map.py` | the figure above: the nodes and the cheapest way in from two starts |
| `arcs_figure.py` | flying at each node against tracking the arcs, from one start: path, thrust, fuel |
| `port_gif.py` | the GIF of the graph pilot and its students from behind the station; needs a run of `distill.py` |
| `navigation_eval.py` | the pilot and the procedure on a Kalman estimate, for a range of sensor errors, with and without thrust errors; resumable; writes `assets/navigation.json` and the figure |
| `distill.py` | block 5: collects the pilot's flights with DART noise, trains four students side by side, evaluates each and the four flown as one, with errors of thrust and navigation; resumable by phase |

```bash
python studies/3_graph_planner/scripts/graph_eval.py                                  # about 20 s
python studies/3_graph_planner/scripts/graph_eval.py --thrust-error 0.1 --angle-error 3
python studies/3_graph_planner/scripts/graph_eval.py --nav-error 0.01
caffeinate -ims python studies/3_graph_planner/scripts/navigation_eval.py   # about 12 min
python studies/3_graph_planner/scripts/graph_map.py
python studies/3_graph_planner/scripts/arcs_figure.py
python studies/3_graph_planner/scripts/port_gif.py --gif studies/3_graph_planner/assets/port.gif
caffeinate -ims python studies/3_graph_planner/scripts/distill.py --run runs/distill/ensemble512   # about 1 h 30 min
```

As a library:

```python
from orbital_rendezvous import RendezvousEnv
from orbital_rendezvous.core.evaluation import rollout
from orbital_rendezvous.core.utils import build_configs, load_config
from orbital_rendezvous.planning.graph import CWGraph, GraphPilot

env = RendezvousEnv(*build_configs(load_config("studies/2_oriented_port/configs/ppo_corridor.yaml")))
pilot = GraphPilot(env, CWGraph(env), seed=0)
print(rollout(env, pilot, seed=10_000).outcome)
```

## Layout

```
studies/3_graph_planner/
├── README.md                # this write-up
├── scripts/
│   ├── graph_eval.py        # the graph pilot on the 200 unseen starts
│   ├── graph_map.py         # the map figure
│   ├── arcs_figure.py       # flying at the nodes against tracking the arcs
│   ├── port_gif.py          # the GIF of the pilot and its students
│   ├── navigation_eval.py   # the pilot and the procedure on a noisy estimate
│   └── distill.py           # the pilot distilled into four networks flown as one
└── assets/                  # figures, the GIF, graph_pilot.json, navigation.json, student.json
```

The graph and the pilot are in `src/orbital_rendezvous/planning/graph.py`, the
student in `planning/distill.py`, the sensor and the filter in
`core/navigation.py`, beside the environment, since any controller can fly on
them; the sampling MPC they use is Part 2's `planning/mpc.py`.

## Tests

```bash
pytest tests/planning/test_graph.py tests/planning/test_distill.py tests/core/test_navigation.py
```

- **Edges.** A transfer flown with the closed-form propagation lands on its
  node to $`10^{-9}`$ m; an arc through the sphere outside the cone is
  rejected, one down the cone accepted (a long one is bowed out of the cone by
  the Coriolis term, which is the corridor's difficulty); an impulse is
  limited to what the thruster gives in a quarter of the flight.
- **Value.** The port is worth the bonus and every node less; every node has a
  way in; along the axis, and beyond 60 m in every direction, further is worth
  less, while beside the sphere a node 25 m out is worth less than one 60 m
  out, which reaches the cone in one manoeuvre; from behind the station the
  cheapest way goes round one side only; down the cone the value grows towards
  the port; a state with no legal way gets the fallback.
- **Pilot.** From behind the station it docks round one side with no
  violation; it plans with the margins on the docking speed, the cone and the
  sphere while the rule stays the true one; the descent starts only inside the cone. A tracked leg
  starts at the chaser, ends on its node at the graph's time of flight, and
  halfway is where the true dynamics coast it; from behind the station,
  tracking the arcs spends less than four fifths of flying at the nodes.
- **Navigation.** The sensor's error grows with the range above its floor;
  without noise the filter follows the true state, velocity included, which
  a wrong transition or a sign in the gain would break; with noise its
  estimate is off by less than half the raw measurement; the controller sees
  the estimate, and its observation is built from it, while the environment
  steps and judges the true state.
- **Student.** The mode names the side the way goes round, read from the node
  furthest round and not from the mouth of the cone; the labels are the
  teacher's commands, not the noisy thrust applied; the student keeps its
  first mode; training fits the labels and keeps the best student on
  validation, not the last, evaluating each of the last epochs; with
  averaging it returns the averaged weights, not the last ones; four copies
  of one student flown as one fly as that student; a saved student comes
  back with its width.

## Roadmap

Step 28, with what failed first, is in **[ROADMAP.md](../../ROADMAP.md)**.

## References

The numbering continues that of [Part 2](../2_oriented_port/README.md#references);
reference 13 is J. A. Starek, E. Schmerling, G. D. Maher, B. W. Barbee &
M. Pavone, *Fast, Safe, Propellant-Efficient Spacecraft Motion Planning Under
Clohessy–Wiltshire–Hill Dynamics*, J. Guid. Control Dyn. **40**, 418 (2017).

## License

MIT, Lorenzo Monti; see [LICENSE](../../LICENSE).
