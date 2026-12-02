# Roadmap

The project was built one reviewable step at a time: each step ended with tests
passing, the README updated, and a commit. The physics and the method behind
every item are in the README of each part; this file records what was done, in
what order, and what each step taught. The steps are numbered across the three
parts, and the code refers to them by number.

- [Part 1 — Free docking](#part-1--free-docking), Steps 0–13 ([README](studies/1_free_docking/README.md))
- [Part 2 — Through a port](#part-2--through-a-port), Steps 14–27 ([README](studies/2_oriented_port/README.md))
- [Part 3 — Graph planner](#part-3--graph-planner), Steps 28–30 ([README](studies/3_graph_planner/README.md))

# Part 1 — Free docking

## Step 0 — Repository skeleton

- [x] `src/` package layout, editable install, `pyproject.toml` with ruff and pytest
- [x] Every parameter in `studies/1_free_docking/configs/ppo_default.yaml`, none hard-coded
- [x] Design choices: planar motion only, continuous thrust, PPO, physics kept apart from the RL code
- [x] README and this roadmap

## Step 1 — Clohessy-Wiltshire dynamics

- [x] Closed-form state-transition matrix $`\Phi(t)`$
- [x] Zero-order-hold input matrix $`\Gamma`$ by Van Loan's method, evaluated once
- [x] One step as two small matrix products, on single states or batches
- [x] Tests: $`\Phi`$ from Van Loan against the closed form, secular drift, closed $`2\!:\!1`$ orbit, step composition, the Coriolis limit for $`n \to 0`$

*Lesson.* A test expecting a pure double integrator for $`n \to 0`$ failed on
terms of $`10^{-13}`$: they were the first-order Coriolis coupling, now checked
explicitly, sign included. Also: scipy 1.15 wheels do not load on macOS 27, so
scipy is pinned below 1.15.

## Step 2 — Gymnasium environment

- [x] Normalised observations with finite bounds, thrust saturated per axis
- [x] Random seeded starts between 80 and 200 m
- [x] Four outcomes: docked, crashed, escaped, and timeout as a truncation
- [x] Docking decided on the closest approach of the whole step, so a fast chaser cannot tunnel through the target
- [x] Tests: each outcome forced in one step; `check_env` with warnings as errors

*Lesson.* A random policy never docks in 200 episodes: a terminal reward alone
gives PPO nothing to learn from, which is why Step 3 was needed.

## Step 3 — Reward

- [x] Potential-based shaping towards the target, under a glide slope ending at the docking speed
- [x] Fuel cost per m/s of $`\Delta v`$, and a $`\pm 100`$ terminal reward
- [x] Zero potential on terminated states; every term returned separately in `info`
- [x] Tests: the sign of every term, and the telescoping sum to $`10^{-12}`$

*Lesson.* With $`\gamma \lt 1`$ and a negative potential, standing still earns
$`(\gamma - 1)\,\Phi \gt 0`$. It does not affect learning, but it makes the
shaped return useless as a progress measure: plot the unshaped one.

## Step 4 — Live training window

- [x] Stable-Baselines3 callback: true return and $`\Delta v`$ per episode, trajectory of one environment
- [x] One real training episode replayed sped up every $`N`$, the curves refreshed every rollout
- [x] Redesigned as a game view anyone can follow: space scene, Earth below, station, chaser with an engine flame, closing banner
- [x] Status bar and legend moved off the scene, after both were found covering the chaser
- [x] PPO losses dropped from the window: they do not say whether the agent is improving
- [x] Tests: callback bookkeeping on episodes with known outcomes, status bar against the true state, all off-screen

## Step 5 — Training

- [x] `train.py`: parallel environments, checkpoints, CSV log, per-episode rows, a copy of the config per run
- [x] Config loading that rejects unknown keys and a shaping discount different from the training one
- [x] First run: **0 % docking** after 2 million steps
- [x] Diagnosis: with $`\Delta t = 1\ \text{s}`$ the agent looked 100 s ahead while an approach takes about 1000 s, and fuel cost more than approaching earned
- [x] Fix: $`\Delta t = 10\ \text{s}`$, 300-step episodes, $`w_r = 20`$, $`w_f = 2`$
- [x] Result: **200 / 200** docking on unseen starts, in the same 2 minutes

*Lesson.* The timescale of the decisions mattered more than any hyperparameter.
Also: the test comparing the YAML with the code defaults caught PyYAML reading
`6778.0e3` as a string.

## Step 6 — Classical baselines and evaluation

- [x] LQR on the exact discrete dynamics, parametrised by the time constant of its implicit glide slope and by a fuel weight
- [x] Ideal two-impulse transfer, minimised over its duration
- [x] `evaluate.py`: 54 LQR tunings swept, only those that always dock compete; table, plot and JSON
- [x] Tests: Riccati residual, closed-loop stability, slowest mode $`e^{-\Delta t/\tau}`$, two impulses landing exactly on the origin

*Lesson.* Two corrections. The LQR is not fuel-optimal here, since it penalises
$`|\mathbf{u}|^2`$ while the fuel paid is $`\sum|\mathbf{u}|`$. And the first LQR
tuning never docked, because its velocity weight hid a glide slope with a time
constant of 1000 s.

## Step 7 — Side-by-side comparison

- [x] Plan changed: the keyboard game mode was dropped, since a human pilot adds nothing measurable; `pygame` removed
- [x] Game view extracted into a reusable module
- [x] `play.py`: agent and LQR from the same start, same scale and clock, in a window or as a GIF
- [x] GIF at the top of the README

*Lesson.* On single starts the LQR sometimes docks first: the agent's advantage
holds for the median, and the replay shows it as it is.

## Step 8 — Training GIF

- [x] `train.py --record`: replays captured at chosen moments of the run plus the last one, joined into a GIF, headless too
- [x] Frames shrunk as they are taken; the exact theme colours added to the GIF palette
- [x] Fixed a headless replay that drew the first step instead of the last
- [x] GIF in the README, showing the agent learning

## Step 9 — README

- [x] Math rewritten for GitHub's renderer, every formula checked through its API
- [x] README reorganised as a technical write-up: physics, control problem, baselines, results, discussion, then installation, layout and tests

## Step 10 — A Markovian episode

- [x] The elapsed fraction of the episode, $`t/T_\mathrm{max}`$, added to the observation
- [x] The timeout made a true end of the episode, since the time limit is now part of the task (Pardo et al., 2018), still without penalty
- [x] Tests: the clock starts at zero and ticks once per step; at the timeout the shaping pays back exactly $`-\Phi(\mathbf{s})`$
- [x] Three training seeds, with and without the clock, on the same 200 unseen starts

| seed | without the clock | with the clock |
| --- | --- | --- |
| 0 | 200 / 200 | 199 / 200 |
| 1 | 200 / 200 | 197 / 200 |
| 2 | **0 / 200** | 200 / 200 |

Start by start, the retrained agent now beats the fastest reliable LQR on fuel
on every one of its 199 dockings, and is slower on only 3 of them.

*Lesson.* On a single seed the change looked like a small step back, 199
instead of 200. Three seeds told the real story: without the clock one run in
three parked 70 m from the target and waited out the episode. A single training
run is an anecdote.

## Step 11 — Trading time for fuel

- [x] Diagnosis: at $`\gamma = 0.99`$ docking late forfeits about 50 points of bonus, against 1.4 saved in fuel, so hurrying is worth 35 times the fuel
- [x] Training moved into the package (`training.py`), shared by `train.py` and the study; the default model reproduced weight for weight
- [x] Fuel curriculum: the fuel weight starts at 2 and rises to its target over the first half of training
- [x] Optional minimum thruster level (`thrust_deadzone`), off by default
- [x] `fuel_study.py`: a grid of $`\gamma`$ and $`w_f`$, three seeds each, in parallel, resumable, stopped cleanly by Ctrl-C
- [x] Costs aggregated over reliable seeds only (docking at least 95 %)
- [x] Result: $`\gamma = 0.999`$, $`w_f = 10`$ docks on 3 / 3 seeds with 0.83 m/s in 710 s, 15 % less fuel than the default agent and below the LQR front at that speed

*Lessons.* Four, each from a measurement rather than a guess.
A heavy fuel cost from the first step reopens the trap of Step 5; a curriculum
fixes it up to a weight of 10, not at 20.
At $`\gamma = 0.99`$ the fuel weight barely matters: the discount decides.
Exploration noise is taxed by the fuel cost, about 0.23 m/s per 1000 s, so a
slow approach looks expensive in training.
A minimum thruster level makes coasting free but ruins the final approach, since
its weakest firing is a hundred times the tidal acceleration near the target:
a negative result, kept as an option.
And a summary that averaged over every seed flattered two configurations with
runs that docked only from the easy starts; costs now come from reliable seeds.

## Step 12 — A Lagrange multiplier on fuel

- [x] The time-budget constraint first proposed was dropped before coding: the agent is already too fast, so "dock within T" would never bind
- [x] `FuelBudget` callback: dock while spending at most $`D`$; the fuel weight is the multiplier, updated by dual ascent on the deterministic policy's fuel, and held at zero until the agent docks in half of its test attempts
- [x] Budget mode in `fuel_study.py`; tests that retrace the worked example of dual ascent
- [x] Result, 3 seeds per budget: every run docks, the multiplier rises to 41–50 (the cap at $`D = 0.45`$), and fuel stays at 0.80–0.89 m/s: the budget is never met

*Lesson.* The multiplier fixed the trap of a heavy fuel cost, since the price
rises only after docking is learned, but not the fuel: a dearer fuel also makes
waiting dearer, because exploration noise burns fuel. Neither a hand-picked nor
a self-tuned weight is the lever; the noise is.

## Step 13 — An engine switch

- [x] `engine_switch` option: a third action; the engine fires only when it is positive, so "off" carries no noise while "on" keeps continuous thrust with no minimum
- [x] The LQR keeps the switch always on; `check_env` passes with the switch
- [x] With a fixed fuel weight of 10, the switch made the trap worse: 0 % docking, engine off 90 % of the time
- [x] With the Lagrange multiplier, 8 million steps, three seeds per budget: $`D = 0.75`$ met on 3 / 3 seeds, 0.74 m/s in 790 s, price settling at 24–34; $`D = 0.6`$ reliable on 1 / 3
- [x] A probe at $`D = 0.45`$: 0.58 m/s in 1100 s, engine off two steps in three, but 60 % docking
- [x] `fuel_summary.py`: the fuel story in one plot, 0.98 → 0.83 → 0.82 → 0.74 m/s

*Lesson.* The switch was the right lever, removing the tax on exploration noise,
and made a budget reachable for the first time. What is left is exploration
itself: a slow approach that docks every time exists, but PPO finds it only
some of the time. The fuel line of work stops here, with diminishing returns
(−15 %, then −11 %) and a clear account of each obstacle.

# Part 2 — Through a port

## Steps 14–25 — An oriented target, with model-free RL

A port on the V-bar, a keep-out sphere of 20 m and an approach cone of 15°.
Twelve steps of reinforcement learning from scratch, each a sub-step below,
the step numbers kept since the code and configurations refer to them.

**Conclusion.** Model-free PPO does not solve the oriented target reliably:
over six seeds of the best configuration (Step 24) the best policies dock
109–160 of 200, median 118, and 1–4 of 47 from behind the station, where the
V-bar procedure docks 200 of 200. Every sub-step removed an obstacle; none
moved the typical result. The limit is exploration, not capacity: the same
network, trained to imitate a teacher, docks 596 of 600 (Steps 16–20). Behind
the station two manoeuvres, round either side, are about equally good; a
Gaussian policy averages them, and trial and error over 100–300 decisions
under a hard constraint rarely finds either. The next approach uses the known
dynamics to plan (Step 26).

### Step 14 — An oriented target

- [x] Keep-out sphere of 20 m around the station, entered only inside a 15° approach cone around the docking axis (the V-bar); a violation is checked along the whole step and ends the attempt; `studies/2_oriented_port/configs/ppo_corridor.yaml`
- [x] Baseline: the V-bar procedure, an LQR to a hold point 30 m out on the axis, then sliding along it with a steady radial thrust against Coriolis; 200 / 200, no violation, 1.06–1.23 m/s
- [x] Reference: the default agent violates the zone 199 times in 200, the fastest LQR 200 times
- [x] Attempt 1, the rule from the start: the agent stops approaching
- [x] Attempt 2, a potential towards the mouth of the cone at 15° from the start: the agent never learns to dock, even with violations free (checked against the straight potential: 97 % against 0 %)
- [x] Attempts 3–4, a Lagrange multiplier on violations in a penalty mode (`KeepOutBudget`), fast, then slow and relaxing: docking is learned, then collapses and does not return
- [x] Attempt 5, a curriculum narrowing the cone from 180° (`ConeCurriculum`), with a potential that follows the current cone around the sphere: both runs stop at 90°
- [x] `cone_summary.py` and `studies/2_oriented_port/assets/cone_curriculum.json`

*Lesson.* The agent can shift its direction of arrival a little at a time, down
to the front half of the station; it cannot find, in small steps, the different
manoeuvre that a start behind the station needs, going around it. Helping it
with a clever potential did more harm than good twice. On the full corridor,
the classical procedure wins: the knowledge that solves it fits in a few lines.

### Step 15 — Two curricula for the corridor

- [x] `start_angle_range_deg` option: starts drawn within an angle of the docking axis; with every direction allowed, a seed selects the same start as before, so every earlier result holds
- [x] Curriculum logic shared in `MasteryCurriculum`; `StartCurriculum` widens the starts, tested on the outer 30° of the range only
- [x] Attempt 1, the start curriculum alone at a 15° cone, 8 million steps, two seeds: **no docking in 27 000 episodes** per seed, not even from in front of the port
- [x] Diagnosis: the Coriolis term $`2n|\dot{y}|`$ pushes an approach along the V-bar out of the cone; the default agent, from the front, docks 0 times in 100 with a 15° cone and 83 with a 60° cone
- [x] Fix: the two curricula in sequence, the cone narrowed on front starts first (`after=`), then the starts widened; `training.start_curriculum` in `studies/2_oriented_port/configs/ppo_corridor.yaml`
- [x] Result, 32 million steps, three seeds: the cone reaches 15° on 3 / 3 seeds in 1.6–2.0 million steps; the starts reach 145°, 155° and 55°; 153, 121 and 71 dockings in 200 against 200 for the V-bar procedure
- [x] `corridor_eval.py`: dockings by direction of the start, and costs compared with the V-bar procedure on the starts each agent docks
- [x] `curriculum_summary.py` and `studies/2_oriented_port/assets/start_curriculum.json`; the run's `config.yaml` now records the seed actually used

*Lesson.* The premise of the plan was wrong: a start inside the cone does not
make the straight approach easy, because in orbit the approach is not straight.
Holding the corridor against the Coriolis term was a skill of its own, and
Step 14's curriculum, restricted to starts in front of the port, taught it on
every seed. Going around the station was then learned in small steps of the
start, up to 145–155° on two seeds of three, but not from directly behind, and
twice as much training did not move it. On the starts they dock, the agents are
faster or cheaper than the procedure, never both, and never as reliable.

### Steps 16–20 — A side study: learning from a teacher

- [x] **Set aside** in [`studies/2_oriented_port/teacher_student`](studies/2_oriented_port/teacher_student), with its code, configurations, tests and results: it answered whether a network can fly the corridor (596 of 600 by imitation), not whether reinforcement learning can discover it alone, the question of this project

#### Step 16 — Two learned pilots on the classical plan

- [x] Diagnosis of the Step 15 agents behind the station: from 160–180° they fail 18 times in 18, the best one flying straight into the back of the sphere, and they only ever go around on the side they start from
- [x] Hypothesis: the optimal action jumps between the two sides at 180°, which a continuous network cannot do
- [x] Diagnostic, starts on one side only, four runs: one reached 175° and then lost it, two never docked, one learned and collapsed; the jump matters, but losing what was learned matters more
- [x] `GoToEnv`: fly to a goal point and stop, the default task with the target moved; the goal and the absolute position both observed, since holding still at $`x`$ takes $`u_x = -3n^2x\,m`$
- [x] `HierarchicalPilot`: the V-bar planner (`side_waypoint`, now shared with the procedure), a go-to pilot to the waypoint and the hold point, a final-approach pilot down the corridor
- [x] `BestModel`: the best policy on validation starts is kept, not the last one
- [x] `configs/ppo_goto.yaml`, `configs/ppo_final_approach.yaml`; `corridor_eval.py --go-to --final` flies every pairing; `pilots_summary.py`
- [x] Result, three seeds of each pilot: 100 % on validation for all six; **200 / 200 with no violation for all nine pairings**, 47 / 47 from behind; 1.01–1.31 m/s in 1070–1850 s, against 1.06–1.23 m/s in 1400–1775 s for the procedure

*Lesson.* Two causes were tangled, and a cheap diagnostic separated them
before any new method was built: the plan should decide what a smooth
network cannot, and a learner should get a fixed task and be kept at its best.
With both, the same PPO that could not hold the corridor from behind docks
every time. On cost it matches the classical procedure rather than beating
it, so the win is reliability with learned control, not a better controller.

#### Step 17 — A learned planner

- [x] `waypoint_menu`: 16 directions around the station at 40 and 60 m; the go-to pilot retrained with the menu among its goals (`configs/ppo_goto_menu.yaml`), 100 % on validation on 3 / 3 seeds, 200 / 200 with the rule's plan
- [x] `PlannerEnv`: one step per approach, a discrete choice from the menu, since the best side jumps at 180°; the frozen pilots fly the rest; $`+100`$ for a docking, $`-100`$ otherwise, less $`w_f\,\Delta v`$
- [x] `planner_eval.py`: the rule, learned planners and an oracle that flies all 33 choices from every start
- [x] Oracle: 0.90 m/s against 0.93 for the rule, 3 % of room and no more
- [x] First planner, $`w_f = 10`$, two seeds: 200 / 200, but two choices of 33 and 8–15 % more fuel than the rule
- [x] With $`w_f = 50`$, three seeds: 200 / 200, no violation, 0.91–0.92 m/s, within 0.02 m/s of the oracle, five or six choices, 400 s slower since time is not in the reward

*Lesson.* The discrete choice made the jump that stopped the single agent,
and the planner kept the approach at 200 in 200 from its first run. What it
did not do at first was refine: a reward in which fuel was worth a hundredth
of docking let it stop at the first two choices that never failed. The oracle,
computed before any training, said how much there was to win, 3 %, and so how
to read the result: the learned planner matches the rule and takes the little
the rule leaves, it does not find a better plan.

##### Step 17b — Time in the cost, the rule as a baseline

- [x] Flaw of the Step 17 planner: in front of the port a detour through a point 60 m out on the axis, nearly free in fuel, 580 s longer
- [x] Cost $`J = 50\,\Delta v + 0.01\,T`$ in the reward, the oracle and the choice of the best model; with it the oracle flies straight to the hold point from 151 starts and beats the rule by 1 %
- [x] Reward relative to the rule flown from the same start, $`J_\text{rule} - J`$ (`configs/ppo_planner_relative.yaml`)
- [x] Result, two seeds: 199 and 200 of 200, $`J`$ 68.8 and 66.4, worse than the rule; each planner fixed its choices within 13 000 approaches

*Lesson.* The diagnosis was half right. The reward was noisy, but the
obstacle was exploration: once only a few safe choices were ever tried, no
reward, however clean, could show that the others were cheaper.

##### Step 17c — Learning the planner from the oracle

- [x] `oracle_costs`: every choice flown from a start; `imitate_oracle.py` labels 4000 training starts in parallel and reuses the labels
- [x] `imitation.py`: soft targets on the cost saved, failures at zero; the same network as the PPO planner, saved and evaluated as one
- [x] Result: straight ahead on 152 starts, $`J`$ 63.3, but 197 of 200: three corners cut too close to the sphere, each with a wider choice that docks as its second
- [x] Fix: the expected cost of the choice added to the loss, a failure priced at 200; $`\lambda`$ = 0, 1, 5, 20 gave 197, 198, 199, 200 dockings
- [x] With $`\lambda = 20`$, three seeds: **200 of 200, no violation, $`J`$ 63.6, the oracle's cost**, 1715 s against 1760 for the rule

*Lesson.* On a discrete decision whose options a simulator can fly, learning
from the whole search beat learning from trials. The oracle's cheapest choice
hugs the edge of what is allowed, so imitation alone learned to cut corners;
pricing a failure into the fit, as a reward would, taught it to keep a margin
at almost no cost.

#### Step 18 — More waypoints? Measured, not built

- [x] A planner may return several waypoints; `beam_search`: plans of up to three waypoints, only the three cheapest that dock extended at each level, 219 flights per start instead of about 36 000
- [x] `plan_search.py` on the 200 test starts: the best plan never has a second or third waypoint, not even from behind the station; 151 plans fly straight to the hold point, 49 through one waypoint
- [x] Not built: a planner choosing how many waypoints would learn a constant; distillation (Step 20) removes the remaining rules at once instead

*Lesson.* The cheap measurement came first again, and this time it said stop.
One sphere and one corridor need one point to go around; the idea of learning
the length of the plan was sound, but the problem gives it nothing to learn.

#### Step 20 — One network again: distillation

- [x] Steps 18 and 19 set aside: distillation removes the remaining rules at once, since the student has no menu, sequence or thresholds
- [x] `distillation.py`: the teacher is the system of Step 17c; its flights record the student's observations and the teacher's commands as labels, with noise on the thrust applied but not on the labels (DART)
- [x] Noise of 0.2 everywhere: the teacher docked 8 flights in 40; of 0.05: one in four failed. Noise of 0.1 only beyond 40 m, and 0.02 everywhere: 11 829 of 12 000 docked
- [x] Student with two heads on a shared trunk: a mode, straight or around either side, chosen once and kept, and a thrust that sees the mode
- [x] First student: 180 of 200, all twenty failures in the last metre, validation swinging between 0 and 84 %
- [x] Fix: steps within 20 m weigh ten times more, a cosine decay of the learning rate, the best student on validation kept; 94–100 % on validation
- [x] The first run of the fix froze the computer: the loader re-read the whole file of flights for every one of 12 000 flights, and two runs in parallel asked for hundreds of gigabytes. Arrays are now read once (`load_flights`), and a run peaks at 0.54 GB
- [x] Result, three seeds, run in parallel: **199, 197 and 200 of 200**, 596 of 600, 0.92 m/s in 1690–1720 s, cheaper than the procedure on every docked start

*Lesson.* The same network that could not learn the corridor from scratch
learned it from a teacher, once it was given a discrete choice where the
behaviour jumps and weight where precision matters. And a memory bug is a
bug like any other: measure a run's peak on a short trial before launching
long or parallel ones.

### Step 21 — Back to RL from scratch: a reverse curriculum

- [x] `ReverseCurriculum`: starts a few metres from the port first, then further out and further round, the smallest distance kept at 2 m; `set_start_region`; inside the keep-out sphere a start lies in the cone
- [x] First run: stuck at the first stage for 20 million steps. The starts kept the task's random velocity, about 6 cm/s, and left a cone 1 m wide in one or two steps; even an LQR docked 50 times in 200. Fix: the start velocity shrinks with the distance within 15 m, $`\mathbf{v}_0 \min(1, r_0/15\ \text{m})`$, so that drifting out of the cone takes about eight steps from anywhere; a simple controller then docks 172–188 in 200 on the first stages
- [x] Second run: the agent flew 125 m away from the port and waited out the episode: near a narrow cone violations came far more often than dockings
- [x] A timeout priced as a failure (`timeout_reward`): never docked, stopped at 5 million steps
- [x] The approach cone opened on the first stage and narrowed, as in Step 15: the cone reaches 15° in 1.2–1.6 million steps, the first stages follow
- [x] Eight stages: stuck at 40 m and 45° (from 10° in one stage) at 75–80 %. Twenty-one stages, 10° at a time: through 35° in 2–3 million steps, stuck again at 45°, 75 %
- [x] Violations on the rim, 19 m out, 22° off the axis. A shaping path with a margin (a sphere of 25 m, a mouth of 7°): still 75 %. Half the starts from the stage's frontier: 70 %, and one seed collapsed. A slower glide slope, $`\tau = 400\ \text{s}`$: 75–85 %, and the chaser still reached the rim at 0.20 m/s
- [x] SAC in place of PPO (`studies/2_oriented_port/configs/sac_corridor_reverse.yaml`, 256×256, 3 million steps, two seeds): about 1000 steps/s against 8000 for PPO; the cone reached 15° at 2.25 million steps on one seed and 30° on the other, and neither reached the 45° stage

*Lesson.* Check that the first stage of a curriculum is solvable, by a
simple controller, before training on it. The cone opened first is again what
lets the agent learn to dock under the rule. The wall at 45° held against four
changes to the curriculum and the reward, and SAC did not reach it. It looked
physical, an arrival too fast to turn; Step 22 shows it is not.

### Step 22 — What the wall at 45° is

Two seeds of 10 million steps each, the curriculum of Step 21 otherwise unchanged.

- [x] A graded failure penalty (`rewards.graded_failure`, off by default; `studies/2_oriented_port/configs/ppo_corridor_graded.yaml`): a crash or a violation costs $`-100\,[\alpha + (1-\alpha)\min(1, e_\theta + e_v)]`$, $`\alpha = 0.5`$, with $`e_\theta`$ the angle outside the cone over 30° and $`e_v`$ the speed above the glide slope over 0.10 m/s, both where the chaser entered the sphere; a runaway keeps −100. The idea comes from fine-grained training [Pirovano, Milanesio et al., 2025]: tell a near miss from a wide one. Result: 70–75 % at 45°, unchanged. The violations entered at 0.21–0.23 m/s, the speed error saturated, and the median miss was 1: the penalty stayed binary exactly where it mattered
- [x] A discount of 0.995 instead of 0.99 (`studies/2_oriented_port/configs/ppo_corridor_gamma.yaml`), since with 0.99 a docking 27 steps away is worth 0.76 of the bonus and one 80 steps away 0.45, which pays for haste: 75–85 % at 45°, unchanged; the early stages were slower
- [x] The diagnosis, on 200 new starts between 28 and 40 m and 35–45°: the wall is one-sided. From $`x \lt 0`$ the agents docked 81–99 of 100; from $`x \gt 0`$, 5–23 of 100. Dockings also peaked at 0.20–0.22 m/s, so speed was never the cause
- [x] The trajectories: one manoeuvre learned, over the sphere at $`y \approx 25\ \text{m}`$ towards $`+x`$ and down the cone. From $`x \gt 0`$ it loops and cuts into the sphere about 30° off the axis
- [x] The test: the same network flown as in a mirror on the $`x \gt 0`$ starts ($`x, \dot{x}, u_x`$ with their signs flipped) docks 172 and 161 of 194, against 47 and 9 unmirrored. The Clohessy-Wiltshire equations are not symmetric under $`x \to -x`$, but over one approach the difference costs a few per cent, not seventy

*Lesson.* Two changes to the reward did not move the wall because the wall
was not in the reward. Its cause was in the learning: PPO found the
manoeuvre on one side and the network did not carry it to the other. The
measurement that found it, success split by side, was cheap and should have
come before the remedies; an average over both sides hid a 90 % and a 15 %.

### Step 23 — A mirror for the two sides

- [x] `mirror_symmetry` (off by default; `studies/2_oriented_port/configs/ppo_corridor_mirror.yaml`): a start outside the keep-out sphere with $`x \gt 0`$ is shown to the agent as on the side $`x \lt 0`$, with $`x`$, $`\dot{x}`$ and $`u_x`$ flipped for the whole episode; the side is fixed at the start, since the manoeuvre crosses the axis on its way into the cone
- [x] First version, every start mirrored and the true side given as an extra input: stuck at the first stage, 60–65 % and 15 % at 4 million steps. Next to the port the Coriolis term pushes the chaser out of the cone always towards the same side; there the problem is not symmetric
- [x] Starts inside the sphere never mirrored, the side still an input: stuck at the first stage again, although the task there was unchanged. The constant extra input changed the network and its training
- [x] No extra input: within 20 m the training is now the one of Step 21, bit for bit, a test pins it. Two seeds of 10 million steps: **seed 1 passed the wall**, the first agent from scratch to do it, and reached 85° at 60 m; from new starts at 45° it docks 89/99 from $`x \lt 0`$ and 97/101 from $`x \gt 0`$, at 75° 74/99 and 94/101. Seed 0 stayed at 45°, its two sides now even but weak, 33/99 and 48/101
- [x] Three seeds of 32 million steps, as in Step 15: the curriculum reached 105°, 155° and 155° (Step 15: 55°, 145°, 155°); seed 1's training success fell to nearly zero at 26 million steps and partly came back
- [x] On the 200 unseen starts of Step 15 (`studies/2_oriented_port/scripts/corridor_eval.py`, which now flies the V-bar procedure without the mirror: it commands the true thrust, and through the mirror it docked 106 of 200): **152, 126 and 45 of 200** (best on validation: 143, 120, 58), against 153, 121 and 71 in Step 15. By direction, for the best seed: 97/97 within 90°, 44/56 between 90° and 135° (Step 15: 51), 11/47 from behind the station (Step 15: 5). The procedure docks 200 of 200

*Lesson.* The mirror removed the wall it was built for: the curriculum now
passes 45° on every seed, and the two sides dock alike. On the whole task it
did not pay: the best seed docks 152 of 200, as Step 15 did, and from behind
the station it still fails four times in five. The wall at 45° was one
obstacle of several, and the next one, behind the station, is the one Step 15
already found. Two smaller lessons: a symmetry helps only where it holds,
since next to the port it does not and imposing it there broke the easy stage;
and a change meant to be invisible must be made invisible, as an extra input
that looked harmless was not. The evaluation had its own trap: a classical
controller flown through the agent's mirror.

### Step 24 — The side chosen by the agent

- [x] `side_choice` (off by default, needs the mirror; `studies/2_oriented_port/configs/ppo_corridor_side.yaml`): the action gains a last component $`a_s`$, read once, on the first step of a start outside the keep-out sphere; $`a_s \lt 0`$ shows the world as in a mirror from the next step on. Choosing the mirror is choosing the side: one manoeuvre is learned, flown on either side. A Gaussian policy cannot say "left or right" where both are good; one sign drawn once and kept turns the average into one whole manoeuvre or the other. Policy and value keep separate networks, as before: one change at a time
- [x] Two seeds of 10 million steps: the curriculum reached 125° and 135° (Step 23 at 10 million: 45° and 85°)
- [x] Three seeds of 32 million steps: the curriculum reached 145°, **180°** (the whole task, a first) and 135°. On the 200 unseen starts: **163**, 105 and 100 of 200 (best on validation: 160, 115, 109). For the best seed: 97/97 within 90°, 46/56 between 90° and 135°, **20/47** from behind the station (Step 15: 5, Step 23: 11). The best of Steps 15 and 23 docked 153 and 152
- [x] What the agents chose: a fixed rule by the sign of $`x_0`$, 192 times in 200 for the best seed, the same rule as Step 23's mirror (one seed learned the opposite, equivalent convention). Behind the station the best seed docks 73 of 160 starts more than 20 m off the axis, and 1 of 40 within 20 m: there it crosses the axis behind the station and enters the sphere. The hard starts are where the natural drift, $`\Delta y = -12\pi\,x_0`$ per orbit, picks no side
- [x] Three more seeds, 3 to 5, the configuration unchanged, to see how much a single seed says: 122, 0 and 96 of 200 at the end (seed 4 forgot everything; best on validation 122, 113, 122). Over six seeds the best policies on validation dock **109–160 of 200, median 118**; 163 was one seed in six. From behind the station: 1–4 of 47 on five seeds, 17–20 on one

*Lesson.* A choice made once helped where the averaging had hurt: the best
seed went further, round the whole station, and docked more often than any
agent before it. It did not help the typical seed, which docks about 118 of
200; three seeds were not enough to tell a lucky seed from a method, and the agents did not use
the freedom they were given: they kept the rule of the mirror. Behind the
station, near the axis, is now the last hard part, and it is the place where
the physics gives no preference; that is where to look next.

### Step 25 — Brakes on PPO

- [x] The logs of Step 24: the updates never shrank. The median KL divergence between the new and the old policy stayed near 0.02 for the whole run, a twentieth of updates passed 0.06, a fifth of the samples were clipped, and the training success fell to zero and back
- [x] `training.ppo_stability`, off by default: a learning rate falling linearly to `learning_rate_final`, and `target_kl`, which stops the epochs of an update once the KL passes 1.5 times it (`studies/2_oriented_port/configs/ppo_corridor_stable.yaml`: $`3 \times 10^{-4} \to 3 \times 10^{-5}`$, 0.02)
- [x] Three seeds, stopped at 11 million steps: two still at the first stage, narrowing the cone, and one at the fourth, where Step 24 had been at the ninth by 4 million. The KL had only fallen to 0.016, so the brakes rarely acted, and the cause of the slowdown is not proven; the six seeds of Step 24 without them all passed 45° within 6 million steps
- [x] Not done: replaying the starts of earlier stages. The curriculum already draws them, since every stage covers its whole region from 2 m; at the last stage a quarter of the starts are within 45° of the axis

*Lesson.* A diagnosis from the logs was right in what it measured, large
updates, and wrong in what it promised: slowing every update slowed the
learning first. Forgetting is better handled by keeping the best policy,
which turned seed 4 from 0 to 113 of 200, than by braking the training.

## Step 26 — Model-based: planning with a learned value

The dynamics are known exactly, $`\mathbf{s}_{k+1} = \Phi\,\mathbf{s}_k + \Gamma\,\mathbf{u}_k`$,
and model-free RL learns them again from samples. A planner uses them: at
every decision it simulates many thrust sequences over a horizon $`H`$ and
flies the first thrust of the best, with a value learned from experience
beyond the horizon,

```math
\mathbf{a}_t = \arg\max_{\mathbf{a}_{t:t+H}} \sum_{k=0}^{H-1} \gamma^k\, r(\mathbf{s}_{t+k}, \mathbf{a}_{t+k}) + \gamma^H\, V_\theta(\mathbf{s}_{t+H})
```

as in TD-MPC or, for discrete actions, AlphaZero. The search tries both sides
of the station and keeps the better, sees the keep-out sphere before entering
it, and leaves the long horizon to $`V_\theta`$. No plan is written by hand and
no teacher is used: the agent still learns from its own reward.

- [x] `planning.py`: a cross-entropy planner on the closed-form propagation, scored with the environment's own outcomes and fuel, in the same order, plus $`\gamma^H V(\mathbf{s}_H)`$ if the horizon ends first; `studies/2_oriented_port/scripts/plan_eval.py` flies it on the 200 starts in parallel
- [x] Check without the port: it docks, 0.71 m/s in 1120 s on the first test start, cheaper than the default agent
- [x] With the port, a long horizon and no knowledge beyond it ($`V = 0`$, or the straight distance, horizon 50 steps): **0 of 200**. It reaches the rim of the keep-out sphere and stops: over 500 s nearly every sampled sequence leaves the narrow cone, so not entering scores best
- [x] A short horizon and the straight distance (10 steps): 22 of 200, 120 violations
- [x] A short horizon and the shaping potential as $`V`$, which measures the way around the sphere: 116 of 200 with 10 steps; **195 of 200 with 20 steps, no violation, 45 of 47 from behind the station**, 1.13 m/s in 1260 s, against 200 of 200 and 1.06–1.23 m/s for the V-bar procedure; about 0.1 s per decision
- [x] `value.py` and `studies/2_oriented_port/scripts/value_loop.py`: $`V = \text{prior} + \Delta V_\theta`$, the prior the straight distance, the correction a network fitted to the returns $`G_t = r_t + \gamma G_{t+1}`$ of the planner's own flights, with the environment's fuel and outcomes only; the starts from the port outwards, a stage further once 90 % of the outer starts dock
- [x] Without the prior the loop cannot start: with $`V = 0`$ the planner docked 4 of 30 even from 2–10 m. With it, 30 of 30
- [x] The correction everywhere: 92 % at the first stage became 6–15 %, with or without five networks penalised by their spread. The value learned next to the port, +112 at 2 m, was above the +100 of docking: the planner hovered there, safe, rather than try the exact slow arrival its sampling rarely finds
- [x] Off within 25 m: stuck at 40 m, 31 escapes in 64, since beyond its data the network invented high values. Off within 25 m and allowed only to lower the prior: through 30°, stuck at 45°, the chaser parked against the side of the sphere, 22 m out, where the network was off and the prior pushes into the sphere. Five networks and a zone of 8 m: collapse at the first stage
- [x] Off only down the cone within 25 m, where the port is in sight, and penalty only: **through 45°**, then stuck at 60 m and 65° after 18 iterations, 69–88 %; failures went round the wrong side and stopped behind the station, or hovered 4 m from the port
- [x] On the 200 unseen starts: **100 of 200, no violation**, 15 of 47 from behind the station. The same planner with the prior alone: **100 of 200**, 7 of 47 from behind and 36 of 56 at 90–135° against 26. The learned correction moved dockings between directions and added none (`studies/2_oriented_port/assets/learned_value_evaluation.json`)

*Lesson.* The search with a value written from the geometry docks 195 of 200;
the value learned from the search's own flights, in five forms, did not
improve on the bare distance. Each form failed for a reason that could be
measured, and each is general to planning with a learned value: a value
estimated well on average becomes a trap where the search cannot execute the
last step (it hovers on a plateau short of the goal); a network is believed
where it has no data (the planner flies to its inventions); and a zone that
switches the network off must follow what the search can see, not a
distance. Learning the value is not hopeless, but it needs more than a
sampling planner and Monte Carlo returns: a better search for the final
metres, or values trained on the states the search imagines, not only those
it flies. Model-free reinforcement learning stopped at a median of 118, the
planner with a learned value at 100, the planner with the hand-written value
at 195, and the classical procedure at 200.

## Step 27 — Go-Explore: find the trajectories first, then learn them

The results so far split the problem in two. A network imitating good
trajectories docks 596 of 600 (Step 20), and a search with a good value docks
195 of 200 (Step 26): learning to fly is not the obstacle. Finding the good
trajectories alone is: from behind the station the chaser must go round one
side, and at the port it must arrive slowly to the centimetre, and neither
trial and error (Steps 14–25) nor a learned value (Step 26) found both.
Go-Explore [Ecoffet et al., 2021] separates the two parts.

- [x] Phase 1, explore without learning (`go_explore.py`): an archive of *cells*, the states reached so far grouped by position and speed; each round returns to a cell, restoring the simulator's state, and explores from it with a few random thrusts; a new cell, or a better way to an old one, enters the archive, with the thrusts that reached it
- [x] Probe on 10 starts from behind the station (150–180°, 80–200 m). Cells of 5 m chosen by visit count alone: **0 dockings** after 100 000 rounds each; the archive reached the mouth of the cone, 21–28 m out, and no further
- [x] The cell to return to weighted also by its distance to the port, $`w = e^{-r/30\ \text{m}} / \sqrt{n+1}`$, the generic prior of Step 26, and random thrusts of random magnitude: **8 of 10** in 200 000 rounds; the other two stopped 2.5 m from the port
- [x] Cells that shrink next to the port, from 4 m to 0.5 m: on a 5 m grid the last metres were one cell, in which the archive could not get closer. **10 of 10**, the first docking after 21 000–44 000 rounds, about two minutes per start; each replayed from a fresh reset, it docks again with no violation, 1.15–2.52 m/s in 1410–2630 s
- [x] Phase 1 on 400 starts in every direction (`studies/2_oriented_port/scripts/go_explore.py`, seeds from 100 000, far from the evaluation's): **393 of 400 dock on replay, no violation**; 92/93 within 45°, 101/102 at 45–90°, 106/110 at 90–135°, **94/95 from behind the station**. Median 1.66 m/s in 1780 s, against 1.06–1.23 m/s in 1400–1775 s for the V-bar procedure: the exploration finds a way, not the cheapest. About 1.5 minutes per start (`studies/2_oriented_port/assets/go_explore_phase1.json`)
- [x] Phase 2 by imitation (behaviour cloning on the 393 dockings, 71 738 pairs): **2 of 200**, 197 violations. The thrusts found are half random, the network fits barely half of their variance, and the first error leaves it where no example goes. The distillation of Step 20 worked because its teacher could be asked again off its path; these trajectories cannot
- [x] Phase 2 by the backward algorithm: PPO started from states of the dockings, $`k`$ steps before their end, the cone first opened as in Step 21, $`k`$ raised by 10 once the deterministic agent docks 80 % of 40 attempts. Two seeds of 15 million steps reached $`k`$ = 115 and 85 of a median 178; on the 200 unseen starts 48 and 73 of 200, 40 of 41 in front, 0 of 47 from behind, since the starts never reached the true ones. Not a final result
- [x] Go-Explore as a planner instead (`GoExplorePlanner`): explore from the chaser's state on a copy of the simulator, fly the best docking found, explore again every 30 steps; a replan keeps searching 2000 rounds after its first docking. On the 200 unseen starts, with no thrust error: **198 of 200**, 41/41, 55/56, 56/56 and **46 of 47 from behind the station**, two violations; 1.88 m/s in 2035 s; about seven searches and 5.4 minutes of computing per flight (`studies/2_oriented_port/assets/go_explore_planner.json`)
- [x] The plan found at the start flown open loop, with a thrust error of 10 % in magnitude and 3° in direction each step: **9 of 200**, 174 violations. A fixed sequence does not survive imperfect thrust; replanning is what would. The same errors with replanning were not measured: the run was stopped
- [x] Replanning with thrust errors, and a phase 2 that leaves a network: closed by Steps 29 and 30, not here. The graph pilot replans under thrust errors (Step 29) and a network that no longer searches comes from distillation (Step 30); the Go-Explore planner itself was not rerun with thrust errors

*Lesson so far.* Exploring from an archive of saved states found what trial and
error never did, a way through the port from every direction, and as a planner
it docks 198 of 200 with no teacher and no plan written by hand. It is a
search, not a learned policy: minutes per flight and 60 % more fuel than the
procedure. Turning what it finds into a network is the open half: copying its
thrusts fails, and the backward algorithm learns, but slowly, the same
reinforcement learning the exploration was meant to help.

# Part 3 — Graph planner

## Step 28 — A graph of exact manoeuvres as a map

Design and results in the [README of Part 3](studies/3_graph_planner/README.md).
Blocks 1–3 follow Starek, Pavone and co-authors (J. Guid. Control Dyn., 2017).

- [x] The repository reorganised into a shared library (`core`, `rl`, `planning`, `viz`) and three studies, each with its README, configurations, scripts and results
- [x] `planning/graph.py`: 201 nodes round the station, only the cone inside the keep-out sphere; edges by the exact CW transfer for 200, 400 and 800 s, kept if the arc is legal and each impulse fits in a quarter of the flight at 2 mm/s²: 6732 edges, built in under a second
- [x] The value by Dijkstra on $`\Delta v + 0.001\,T`$, then in reward units along each cheapest way: every node reaches the port, and from behind the station the shortest path goes round one side
- [x] The graph as the MPC's value beyond its horizon: **0 dockings** in four forms. Impulsive transfers promised an easy docking later and the planner hovered 8–10 m from the port; with impulses limited by the thruster and nearly continuous times it hovered at 10 m, since the end of its horizon was the same from anywhere near; with a glide-slope value in the cone and a horizon of 100 s it docked 6 of 6 from near the port, but from behind it parked on a node 80 m out
- [x] The graph as a map (`GraphPilot`): the cheapest way, node by node, flown by a sampling MPC with a horizon of 100 s and the distance to the current node as its value; inside the cone the glide-slope descent; a new way when progress stalls. 10 of 10 from behind the station
- [x] On the 200 unseen starts: **198 of 200, 47 of 47 from behind the station**, 1.87 m/s in 1080 s, 8 ms per decision; the 200 flights in 22 s (`scripts/graph_eval.py`, `assets/graph_pilot.json`)
- [x] With a thrust error of 10 % and 3° on every step: 130 of 200, 69 crashes at the port, which the pilot reached at 0.049–0.050 m/s. Planning with a docking speed of 80 % of the limit: **199 of 200**, and still 198 without errors
- [x] Block 5, `planning/distill.py` and `scripts/distill.py`: the pilot flies 4000 training starts with DART noise (0.1 beyond 40 m, 0.02 within), and a two-headed student, as in Step 20, learns its commands; the mode is the side of the way's node furthest round (read from the node nearest the station, every way round had read as straight in: a test caught it, and the first run was restarted)
- [x] First student: 126 of 200, 28 of 47 from behind; 62 of its 73 violations were entries into the sphere at a median 17°: the teacher's way passed on the rim of the cone
- [x] The graph's arcs kept 5° inside the cone (`cone_margin_deg`): the teacher docks 197 of 200 (199 with thrust errors), its student **133 of 200, 43 of 47 from behind the station**, 137 with thrust errors. From the front it got worse, 15 of 41: the way in from the front is one long arc down the axis, entered at up to 0.24 m/s
- [x] The glide slope on the graph's arcs inside the sphere, $`|\mathbf{v}| \le v_d + r/\tau`$ with $`\tau = 400`$ s (`glide_time`): the teacher docks 195 of 200 (198 with thrust errors); its student, 4000 flights, 136 of 200: from the front 31 of 41, but fewer from behind. Each change to the teacher moved the failures between directions and left the total near 130
- [x] 12 000 flights, as in Step 20, the same teacher, two training seeds on the same flights: **180 and 173 of 200**, 39 and 40 of 47 from behind the station, 175 and 178 with thrust errors, 1.40–1.43 m/s, less than its teacher (1.75). Validation peaked at 92 and 83 of 100
- [x] Where the fuel goes: the graph's way promised about 1.0 m/s from the start, the pilot spent 1.56 outside the cone and 0.18 inside, 1.75 m/s in 1050 s, sooner than the way's 1400 s
- [x] The cost of time swept, $`\lambda`$ from 0 to 0.003 m/s per s: the ways got cheaper, 0.64 m/s at $`\lambda = 0`$, the flights did not, 1.75–1.80 m/s; below 0.0003 the ways outlast the flight's 3000 s and dockings fell to 147–158. A smaller weight on the distance to the node, 0.02 instead of 0.2, spent 1.01 m/s but docked 41
- [x] The MPC tracks the leg's exact arc in time, its value the distance to $`\mathbf{r}_\text{ref}(t) = \Phi_{rr}(t)\,\mathbf{p}_0 + \Phi_{rv}(t)\,\mathbf{v}_0^{+}`$ at the end of the horizon, each leg starting from the chaser's state (`GraphPilot(track=True)`, the default): **198 of 200 on 1.05 m/s**, in 1460 s, no keep-out violation, two timeouts from 190 m out; 198 on 1.06 m/s with thrust errors, and on a second seed of the MPC

*Lesson of block 5.* The way round the station, which nobody wrote, ended in a
network: 173–180 of 200, where model-free reinforcement learning on the same
task reached a median of 118. Three changes to the teacher, each aimed at a
measured failure, moved failures between directions; three times the data
moved the total. Two seeds on the same flights agreed within seven dockings,
enough to tell an effect of the data from the noise of one run.

*Lesson of the fuel.* The obvious suspect, the cost of time in the graph, was
innocent: measuring what the graph promised against what the flight spent
showed the gap was in the flying, not in the plan. A horizon of 100 s cannot
see a free arc of 400 s, so the MPC flew straight at each node against the
Coriolis drift. Given the arc as a target in time it coasts, and the pilot went
from 1.75 to 1.05 m/s and from 195 to 198 dockings with one change.

*Lesson.* Used as a value, the graph promised what a weak thruster cannot do,
and a planner that replans every step always found it better to wait. Used as
a map it decides only where to go, and the planner only how to reach the next
point. The same graph, the same MPC: what changed is the role each was given.
Two smaller lessons: a margin on a hard limit is what makes a controller
robust to the errors it does not model, 130 to 199 of 200; and planning on
the right physics, the exact transfers, did in a second what trial and error,
learned values and minutes of search did not.

## Step 29 — Navigation: flying on an estimate

Design and results in the [README of Part 3](studies/3_graph_planner/README.md), block 6.

- [x] `core/navigation.py`: a sensor measuring the position each step, off by $`\sigma = \max(2\ \text{cm},\ \kappa\,r)`$, and a Kalman filter on the exact CW step with the thrust commanded known; the controller sees the estimate through a view of the environment, the physics and the rule see the true state. `ThrustError` moved here from `graph_eval.py`
- [x] `scripts/navigation_eval.py`: the graph pilot and the V-bar procedure on the 200 unseen starts, $`\kappa`$ from 0 to 5 %, with and without thrust errors of 10 % and 3°; `graph_eval.py --nav-error`
- [x] First sweep, the pilot planning on the true corridor: 199, 198, 191, 178 at 1, 2, 3, 5 %, and with thrust errors 187, 178, 169, 151, where the procedure docked 200 up to 2 % and 169 at 5 % with thrust errors. Every failure a keep-out violation, at three places: the last metre at the port (15–29° off the axis), the rim of the cone at 20 m, beside the sphere at 70–80°
- [x] Margins on the corridor in the MPC's model, as on the docking speed: a cone of 10° and a sphere of 21 m (`GraphPilot(cone_margin_deg=5, keep_out_margin=1)`, the default). At 2 % with thrust errors, 22 violations to none. Without errors 198 on 1.11 m/s (1.05 without margins)
- [x] With the margins: **200 of 200 up to 5 %**, against the procedure's 190; with thrust errors 200 up to 2 %, 198 at 3 %, **192 at 5 %**, against 200, 195, 169. The pilot pays in fuel, 1.12 to 1.35 m/s, where the procedure stays at 1.04–1.07

*Lesson.* A new error showed a weakness the old ones had hidden: with the
true state the pilot could skim the corridor's edges safely, and with an
estimate a few centimetres off it could not. It was the same lesson as the
docking speed in Step 28, a margin on a hard limit is what makes a controller
robust to errors it does not model, and the margin had to be on every limit,
not on one. The procedure needed none because it flies down the middle of
the cone; the planner, free to go anywhere legal, goes to the edges.

## Step 30 — The student of the pilot that tracks the arcs

Design and results in the [README of Part 3](studies/3_graph_planner/README.md), block 5.

- [x] The new pilot as a teacher: under DART noise it docks 11 960 of 12 000 training flights; its flights are half as long again, 159 steps against about 105
- [x] A short probe, 3000 flights, two students trained side by side: 144 and 147 of 200, 0.85–0.90 m/s; the two used 0.7 GB together, so seeds can train in parallel. Both seeds collect the same flights, so they are now collected once
- [x] 12 000 flights, 256 units, two seeds: **188 and 144 of 200**, 0.96–0.99 m/s. Validation on 100 starts every 5 epochs had swung between 64 and 93
- [x] Scored every epoch on 300 validation starts and on the test starts (the latter to diagnose only): within a seed the late epochs differ by about five, the seeds by 20; four seeds, median **157**. The same protocol on the old teacher's flights: median **177**, so its 173–180 had been representative, and the new teacher was the harder to imitate. A moving average of the weights halved the swing between epochs and left the seeds as far apart
- [x] 512 units per layer: four seeds, median **186**, 168–195. Four students flown as one (`StudentEnsemble`: the mode by the mean probability, the thrust by the mean): **193**, against 178 for four of 256 and 185 for four of the old teacher's
- [x] In the repository (`train_student(evaluate_last, ema_decay)`, `StudentEnsemble`, `scripts/distill.py` training four seeds side by side): four new students, 167–185 alone, median 179; **flown as one 197 of 200, 44 of 47 from behind, 0.93 m/s**; 195 with thrust errors, 197 and 191 on estimates off by 1 % and 5 %, 188 with thrust errors on top, where the students alone docked 139–168
- [x] The README's results led by one table of the four strongest methods through the port, and two figures: `port.gif`, the graph pilot and the four networks side by side from behind the station (`scripts/port_gif.py`), and `arcs_vs_nodes.png`, the same path flown at the nodes and along the arcs, its thrust and its fuel (`scripts/arcs_figure.py`)

*Lesson.* The 188 of the first seed was luck, and so was the 144 of the
second: one run, or two, could not tell the teacher's effect from the seed's.
Scoring every epoch showed where the spread came from, the seeds and not the
epochs, and only then could each remedy be judged: averaging the weights
treated the smaller spread, the ensemble the larger, and the width the cause,
a teacher whose commands, tied to the arc in flight, a narrow network could
not hold. Each fix was cheap to try once collecting the flights, the costly
part, was done once.

# Possible extensions

In order of priority. Each would be a step of its own, with the same rules:
tests first, the README updated, a commit.

A note on the target's motion: the target *already* moves in this model. The
LVLH frame travels with it along its circular orbit, at about
$`7.7\ \text{km/s}`$ with respect to the Earth, and that motion is what produces
the $`-3n^2x`$ and $`\pm 2n\dot{y}`$ terms, the secular drift and the Coriolis
coupling. The target sits still at the centre of the view only because the view
is the target's own. What the real ISS adds is below: an oriented docking port,
perturbations, and, negligibly, a slightly eccentric orbit.

## 1. Fuel, if taken further

Steps 11 to 13 took the agent from 0.98 to 0.74 m/s and removed, one by one,
the discount, the stay-put trap and the tax on exploration noise. What is left
is finding a slow approach reliably.

- [ ] Longer training, and more seeds, at budgets between 0.6 and 0.75 m/s.
- [ ] A policy conditioned on the preference: the budget as an input drawn at
  random each episode, so one training learns the whole front.
- [ ] Less exploration noise late in training (an annealed or state-dependent
  standard deviation), combined with the engine switch.

## 2. The oriented target, if taken further

Model-free reinforcement learning from scratch stopped at a median of 118 of
200 (Steps 14–25), a planner with a learned value at 100 (Step 26); Step 27
tries Go-Explore. Other families of methods, if that is not enough, in order:

- [ ] DAgger on the distilled students: the students fly, the graph pilot labels
  the states they actually reach, and they are trained again. Their failures
  are keep-out violations off the teacher's way, the states DART reaches only
  by chance; the ensemble is one docking short of its teacher, a single
  student 13 to 31.
- [ ] Wider students still, 1024 units: from 256 to 512 the median went from 157
  to 179–186; whether it keeps rising says whether width was the last limit.

- [ ] Hierarchical reinforcement learning with learned subgoals (HIRO, HAC):
  one network chooses waypoints, another reaches them. With waypoints written
  by hand this docked 200 of 200 (Step 16); learning them from scratch moves
  the exploration problem up a level rather than removing it.

- [ ] A safety filter (a control barrier function) between the policy and the
  thruster, which changes the commanded thrust as little as needed to stay out
  of the forbidden zone; the agent then learns efficiency, not the rule, and
  the result must say so.
- [ ] An off-policy algorithm with Hindsight Experience Replay, which relabels
  each failed approach as a success towards the point it reached.
- [ ] Policy and value on one shared trunk instead of two networks: the
  value then acts as an auxiliary task shaping the policy's features, which
  helps only if the two losses are balanced; with returns of ±100 the value
  loss would dominate unless scaled (Step 24 kept them separate).
- [ ] A differentiable simulation: the Clohessy-Wiltshire step is linear, so
  the policy could be trained by gradients through the dynamics. The outcomes
  that end an attempt, a violation or a docking, are not differentiable, and
  the choice of side stays a local minimum.
- [ ] Neuroevolution (CMA-ES on the weights of the policy): a population
  searches without gradients, but without successes to reward it has no more
  direction than trial and error.

## 3. Three dimensions

- [ ] Add the out-of-plane axis, $`\ddot{z} + n^2 z = u_z/m`$. On its own it is a
  decoupled oscillator and adds little; together with an oriented docking port
  it couples the three axes, so it follows item 2.

## 4. Robustness

- [x] Navigation noise on the observed state, and thrust errors in magnitude and
  direction: for the graph pilot and the V-bar procedure, Step 29.
- [ ] Measure how the learned agents degrade as the noise grows (the
  distilled student first), and a sensor with biases and a filter with an
  imperfect model.

## 5. Perturbations

- [ ] Differential atmospheric drag and the $`J_2`$ term of the Earth's
  oblateness, which make the relative motion depart from the Clohessy-Wiltshire
  model. The exact propagation would give way to numerical integration, and the
  closed form would become the test reference for the unperturbed limit.
- [ ] An eccentric target orbit (Tschauner-Hempel equations). For the ISS,
  $`e \approx 0.0003`$, so this comes last.

## 6. A sounder comparison

- [ ] More training seeds, to put error bars on every number in the README
  (three were run in Step 10, enough to catch a failed run but not for a
  statistic).
- [ ] SAC as a second algorithm, on the same environment and budget.
