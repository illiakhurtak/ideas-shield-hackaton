# Building the interception trajectories: math and algorithm

This document explains, with formulas, how every interceptor trajectory in
this project is constructed: the straight collision course, the curved
pursuit arcs (heading offsets), and the tail-chase geometry. Each section
ends with a pointer to the implementing function. All code lives in
[`simulation/interceptor.py`](../simulation/interceptor.py) and
[`visualization/plot_pursuit.py`](../visualization/plot_pursuit.py).

Conventions: local **ENU** frame ($x$ = East, $y$ = North, $z$ = Up), SI
units, $\hat{z} = (0,0,1)$, $\|\cdot\|$ is the Euclidean norm. Vectors are
bold, hats denote unit vectors.

---

## 1. Target model

The target is an exact constant-velocity point:

$$
\mathbf{p}_T(t) = \mathbf{p}_{T0} + \mathbf{v}_T\, t,
\qquad |\mathbf{v}_T| \approx 29.2\ \mathrm{m/s} \text{ in the default scenario.}
$$

No process noise: the ground truth is a perfect straight line, which makes
the intercept geometry analytic. Two manoeuvre options: `turn_rate_deg_s`
(the coordinated turn above) and `turn_segments` — a schedule of
`(duration_s, turn_rate_deg_s)` pairs that chains straight stretches and
arcs into an A-to-B transit with S-turns or dog-legs, always making
forward progress and never closing a loop. Guidance reads the true
state from the trajectory at every step either way.

*Implemented in `simulation/target_motion.py`.*

---

## 2. Engagement geometry

At any instant let

$$
\mathbf{r} = \mathbf{p}_T - \mathbf{p}_I, \qquad
\mathbf{v}_{rel} = \mathbf{v}_T - \mathbf{v}_I ,
$$

be the **line-of-sight (LOS) vector** (interceptor $\to$ target) and the
relative velocity. Two scalar kinematic quantities drive everything:

$$
R = \|\mathbf{r}\| \quad\text{(range)}, \qquad
\dot{R} = \frac{\mathbf{r}\cdot\mathbf{v}_{rel}}{R}
\quad\text{(range rate; negative = closing)}.
$$

The LOS **rotation-rate vector** decomposes $\mathbf{v}_{rel}$ into a
component along the LOS (pure closure, no rotation) and one across it. For
a vector rotating with angular velocity $\boldsymbol\omega$,
$\dot{\mathbf{r}}_\perp = \boldsymbol\omega \times \mathbf{r}$, which inverts to

$$
\boxed{\ \boldsymbol\omega = \frac{\mathbf{r} \times \mathbf{v}_{rel}}{\mathbf{r}\cdot\mathbf{r}}\ }
\qquad\text{so that}\qquad
\boldsymbol\omega \times \mathbf{r} = \mathbf{v}_{rel} - \dot{R}\,\hat{\mathbf{r}},
\qquad |\boldsymbol\omega| = \frac{\text{across-LOS speed}}{R}.
$$

$\boldsymbol\omega = \mathbf{0}$ **is the collision-course condition**: the
LOS keeps a fixed direction in space, so if both vehicles hold course they
meet. Nearly all guidance logic is about driving $\boldsymbol\omega \to 0$
and keeping it there.

*Computed each guidance step in `simulate_intercept`.*

---

## 3. Pure proportional navigation (PPN)

The guidance law commands a lateral acceleration proportional to the LOS
rate:

$$
\boxed{\ \mathbf{a}_{cmd} = N \,\bigl(\boldsymbol\omega \times \mathbf{v}_I\bigr)\ },
\qquad N \in [3, 5] \text{ typical (default } N = 4).
$$

Properties that follow immediately from the cross product:

1. **$\mathbf{a}_{cmd} \perp \mathbf{v}_I$ always** — the command can only
   *rotate* the velocity, never change its magnitude. Speed stays exactly
   $V$ (tested in `test_speed_is_preserved`).
2. **Collision course $\Rightarrow$ zero command.** If
   $\boldsymbol\omega = \mathbf{0}$ then $\mathbf{a}_{cmd} = \mathbf{0}$:
   a perfect lead launch flies a straight line.
3. **Off course $\Rightarrow$ curvature.** Any initial heading error makes
   $\boldsymbol\omega \neq 0$; the command rotates $\mathbf{v}_I$ so that
   the across-LOS motion shrinks, bending the flight onto a collision
   course. This is the classic proportional-navigation curve.
4. In the usual (near-planar) case $|\mathbf{a}_{cmd}| = N\,V\,|\boldsymbol\omega|$.

**Saturation.** The command is clipped in direction-preserving form:

$$
\mathbf{a}_{cmd} \leftarrow
\begin{cases}
\mathbf{a}_{cmd}, & \|\mathbf{a}_{cmd}\| \le a_{max} \quad (150\ \mathrm{m/s^2} \approx 15\,g),\\[4pt]
\dfrac{a_{max}}{\|\mathbf{a}_{cmd}\|}\,\mathbf{a}_{cmd}, & \text{otherwise.}
\end{cases}
$$

*Implemented in `simulate_intercept`; tested in
`test_command_is_perpendicular_to_velocity`,
`test_command_respects_acceleration_limit`.*

---

## 4. The lead (collision-course) solution

For a constant-velocity target, the intercept point of a straight, constant
speed-$V$ flight solves "target position at $t$ lies on the sphere of
radius $Vt$ around the interceptor":

$$
\|\mathbf{d} + \mathbf{v}_T\, t\| = V\,t,
\qquad \mathbf{d} = \mathbf{p}_{T0} - \mathbf{p}_I .
$$

Squaring gives a quadratic in $t$:

$$
\underbrace{(\mathbf{v}_T\cdot\mathbf{v}_T - V^2)}_{a}\, t^2
+ \underbrace{2\,\mathbf{d}\cdot\mathbf{v}_T}_{b}\, t
+ \underbrace{\mathbf{d}\cdot\mathbf{d}}_{c} = 0 .
$$

* $a < 0 \iff V > |\mathbf{v}_T|$: the interceptor must be **faster** than
  the target, otherwise no solution exists (`None` is returned).
* With $a < 0$ the discriminant $b^2 - 4ac \ge 0$ always, and the smallest
  positive root is taken:

$$
t_{hit} = \frac{-b - \sqrt{b^2 - 4ac}}{2a}.
$$

The **aim point** (lead point) is then $\mathbf{p}_{lead} =
\mathbf{p}_{T0} + \mathbf{v}_T\, t_{hit}$, and aiming the nose straight at
it puts the interceptor on a collision course: $\boldsymbol\omega \equiv 0$
for the whole flight.

*Worked example (default scenario, launch from the radar):* $R_0 = 4957.8$
m, $|\mathbf{v}_T| = 29.19$ m/s, $V = 150$ m/s $\Rightarrow t_{hit} \approx
28.11$ s, intercept point $\approx (2297,\ 3478,\ 642)$ m, path length
$V\,t_{hit} \approx 4217$ m.

*Implemented in `lead_intercept_time` and `_initial_heading`; known-value
tests in `test_lead_intercept_time_*`.*

---

## 5. Heading offsets: building the pursuit arcs

A straight collision course is geometrically perfect but cinematically
boring. The **heading offset** deliberately starts the flight *off* the
collision course so PN has to bend it back, producing a smooth,
parabola-like pursuit arc.

Start from the aim direction

$$
\hat{\mathbf{h}}_0 = \frac{\mathbf{p}_{aim} - \mathbf{p}_I}
{\|\mathbf{p}_{aim} - \mathbf{p}_I\|},
\qquad \mathbf{p}_{aim} = \mathbf{p}_{lead} \ (\texttt{"lead"}) \ \text{ or } \ \mathbf{p}_{T0}\ (\texttt{"target"}),
$$

choose a unit vector $\hat{\mathbf{p}}_\perp$ perpendicular to it, and
rotate the heading by the offset angle $\theta$ in that plane:

$$
\boxed{\ \hat{\mathbf{h}}'_0 = \hat{\mathbf{h}}_0 \cos\theta +
\hat{\mathbf{p}}_\perp \sin\theta\ }
$$

with two choices of plane (`heading_offset_axis`):

| Axis | $\hat{\mathbf{p}}_\perp$ | Effect |
|---|---|---|
| `lateral` | $\dfrac{\hat{z} \times \hat{\mathbf{h}}_0}{\|\hat{z} \times \hat{\mathbf{h}}_0\|}$ | horizontal bow, sideways of the LOS |
| `vertical` | $\dfrac{\hat{z} - (\hat{z}\cdot\hat{\mathbf{h}}_0)\,\hat{\mathbf{h}}_0}{\|\hat{z} - (\hat{z}\cdot\hat{\mathbf{h}}_0)\,\hat{\mathbf{h}}_0\|}$ | vertical loft in the plane containing LOS and up |

(For degenerate geometry the formulas fall back to $\hat{x}$.) Negative
$\theta$ mirrors the arc to the other side (verified by
`test_heading_offset_sign_mirrors_the_arc`).

**Why this yields a chase arc.** The rotated launch heading gives an
initial across-LOS velocity, hence $\boldsymbol\omega(0) \neq 0$, hence a
non-zero command. PN rotates the velocity until
$\boldsymbol\omega \to 0$, i.e. the arc *flattens onto a collision
course*. The heading must turn roughly $\theta$ radians over the flight,
so the required acceleration is of order

$$
\|\mathbf{a}\| \sim \frac{V\,\theta}{t_{hit}}
\quad\left(\text{uniform-turn estimate; measured peaks are larger because the turn concentrates early, e.g. } \theta = 35°:\ \text{est.} \approx 3,\ \text{actual peak } 10.2\ \mathrm{m/s^2}\right),
$$

comfortably inside the $150\ \mathrm{m/s^2}$ budget, which is why offsets
up to $90°$ still hit with sub-metre miss. The bow (max perpendicular
deviation from the launch$\to$impact chord) grows approximately linearly
with $\theta$: $\approx 131$ m at $10°$, $\approx 1337$ m at $90°$ in the
default scenario.

*Implemented in `_offset_heading`; arc tests in
`test_heading_offset_bends_the_flight_into_a_pursuit_arc`.*

---

## 6. Discrete flight integration

The engagement is propagated at fixed step $\Delta t$ =
`guidance_dt_s` (0.01 s). At sample $k$, with target state advanced
analytically ($\mathbf{p}_{T,k+1} = \mathbf{p}_{T,k} + \mathbf{v}_T \Delta t$):

$$
\boldsymbol\omega_k = \frac{\mathbf{r}_k \times \mathbf{v}_{rel,k}}{\mathbf{r}_k\cdot\mathbf{r}_k},
\qquad
\mathbf{a}_k = \mathrm{sat}\!\bigl(N\,(\boldsymbol\omega_k \times \mathbf{v}_k)\bigr),
$$

then the **speed-preserving rotation** and the **trapezoidal rule**:

$$
\mathbf{v}_{k+1} = V\,
\frac{\mathbf{v}_k + \mathbf{a}_k \Delta t}
{\|\mathbf{v}_k + \mathbf{a}_k \Delta t\|},
\qquad
\mathbf{p}_{k+1} = \mathbf{p}_k + \tfrac{1}{2}\bigl(\mathbf{v}_k + \mathbf{v}_{k+1}\bigr)\Delta t .
$$

Normalising $\mathbf{v}_{k+1}$ restores the speed exactly, so the
discrete flight preserves $\|\mathbf{v}\| = V$ to machine precision even
under saturation. The trapezoid is $O(\Delta t^2)$ accurate; at 0.01 s the
end-of-flight position error is orders of magnitude below the 25 m capture
radius (asserted indirectly by `test_lead_aim_is_a_straight_collision_course`,
where the miss must be $\le V\,\Delta t$).

*Implemented in the loop of `simulate_intercept`.*

---

## 7. Termination: closest approach and hit

The engagement ends at **closest approach** ("perigee"), not at a fixed
point. Track the running minimum $R_{min}$ with hysteresis

$$
h = \max\!\bigl(10^{-6},\ 10^{-9} R_0\bigr),
\qquad \text{stop when } R_k > R_{min} + h ,
$$

i.e. when the range has *reliably* started growing again. Two other stops:
$R_k < 10^{-9}$ m (target reached) or $t > $ `max_flight_time_s`.
Truncating at perigee keeps the plotted range series clean and — as a
subtlety the tests exploit — the *sampled* perigee sample can already lie
past the target when $V\,\Delta t$ exceeds the miss distance.

**Hit criterion:**

$$
\text{hit} \iff R_{min} \le R_{cap} \quad (R_{cap} = 25\ \text{m, proximity fuze}),
\qquad
\text{miss distance} = R_{min}.
$$

*Implemented in the loop of `simulate_intercept`;
`test_perigee_terminates_a_missed_engagement`,
`test_no_intercept_when_target_recedes_out_of_time`.*

---

## 8. Tail-chase geometry

A **chase** means the interceptor launches *astern* — behind the target,
along its direction of travel — and overtakes it:

$$
\text{astern} \iff (\mathbf{p}_I - \mathbf{p}_{T0})\cdot\mathbf{v}_T < 0 .
$$

The closure rate then collapses to the speed difference

$$
\dot{R} \approx |\mathbf{v}_T| - V = 29.2 - 150 = -121\ \mathrm{m/s}
\quad\text{vs}\quad \approx -(V + |\mathbf{v}_T|) = -179\ \mathrm{m/s} \text{ head-on},
$$

so the target stays ahead in view far longer. The formal **chase criterion**
at intercept is velocity alignment:

$$
\hat{\mathbf{v}}_I \cdot \hat{\mathbf{v}}_T \to +1 \quad (\text{measured } 0.985 \text{ for }
\texttt{CHASE\_CONFIG}), \qquad \text{head-on would give } \approx -1 .
$$

Because the geometry is already (nearly) a collision course, the lead
solution is itself a straight tail chase; the 25° heading offset adds the
curved approach. *Worked example:* ground site $(5000, 5200, 0)$, $R_0
\approx 2459$ m astern $\Rightarrow$ straight-line solution $t_{hit}
\approx 20.3$ s; simulated with the offset arc: $20.56$ s, miss $0.57$ m.

Five ground launch sites for comparison ship as `CHASE_START_SITES`
(`python main.py --no-show --sites` renders one scene per site):

| Site | Position | Geometry | Outcome |
|---|---|---|---|
| `stern_close` | (4030, 4520, 0) | 1.2 km astern, on track | hit 11.1 s, miss 0.05 m, peak 28.2 m/s² |
| `stern_far` | (6010, 5710, 0) | 3.5 km astern, on track | hit 29.9 s, miss 0.07 m |
| `rear_left` | (3520, 5960, 0) | 1.5 km astern + 1.5 km left | hit 17.5 s, miss 0.12 m |
| `rear_right` | (5750, 3210, 0) | 2.0 km astern + 2.0 km right | hit 22.9 s, miss 0.58 m (hardest, alignment 0.71) |
| `rear_deep_left` | (3860, 7340, 0) | 2.5 km astern + 2.5 km left | hit 28.5 s, miss 0.15 m |

*Scenario in `config.py`; tests `test_chase_scenario_overtakes_from_astern`,
`test_chase_start_sites_all_hit_from_ground`.*

---

## 9. Camera view angle

For camera work the relevant quantity is the angle between the
interceptor nose (its velocity, where a body-fixed camera looks) and the
LOS to the target:

$$
\boxed{\ \alpha = \arccos\!\bigl(\hat{\mathbf{v}}_I \cdot \hat{\mathbf{r}}\bigr)\ },
\qquad 0° = \text{target dead ahead}.
$$

Behaviour on each trajectory type (default scenario):

* **Straight collision course:** $\alpha$ is *constant* at $4.5°$ — on a
  collision course the LOS direction is fixed and the nose points at the
  lead point, so the small off-axis angle never changes.
* **Offset arcs:** $\alpha$ starts near the launch offset ($30° \to
  34°$ measured, $70° \to 74°$) and decays onto the collision-course line
  as PN pulls the lead — a long sweep of continuously changing aspect.
* The series is truncated at the first sample where
  $\mathbf{r}\cdot\hat{\mathbf{v}}_I < 0$ (target passes behind the nose
  plane — a camera would lose it) and never runs past perigee. Note that
  with $V\,\Delta t = 1.5$ m per step, the sampled point nearest closest
  approach can already be $\approx 0.6$ m *past* the target, which would
  otherwise show up as a spurious $175°$ spike.

*Implemented in `view_angle`; figure in `plot_pursuit_sweep`; tests in
`tests/test_pursuit.py`.*

---

## 10. Formula → code map

| Formula / rule | Where |
|---|---|
| $\mathbf{p}_T(t) = \mathbf{p}_{T0} + \mathbf{v}_T t$ | `simulation/target_motion.py::simulate_target` |
| $t_{hit}$ quadratic root | `simulation/interceptor.py::lead_intercept_time` |
| Aim point, heading, offset rotation $\hat{\mathbf{h}}'_0$ | `simulation/interceptor.py::_initial_heading`, `_offset_heading` |
| $\boldsymbol\omega$, $\mathbf{a}_{cmd}$, saturation | `simulation/interceptor.py::simulate_intercept` loop |
| Speed-preserving $\mathbf{v}$ update, trapezoid $\mathbf{p}$ update | `simulation/interceptor.py::simulate_intercept` loop |
| Perigee hysteresis, hit criterion | `simulation/interceptor.py::simulate_intercept` |
| View angle $\alpha$ and truncation | `visualization/plot_pursuit.py::view_angle` |
| Scenario parameters | `config.py::InterceptorConfig`, `CHASE_CONFIG`, `CHASE_START_SITES` |

## 11. Not modelled

* Gravity, drag, thrust transients — the interceptor is a constant-speed
  point mass from the launch instant (no boost phase).
* Sensor noise and track quality — guidance consumes the *true* target
  state every step (ideal data link); radar/KF errors therefore do not
  reach the reported miss distances.
* Target manoeuvres — the target never turns; any real manoeuvre would
  break $\boldsymbol\omega = 0$ and demand PN corrections (and more
  $a_{max}$ headroom).
* Multiple targets, clutter, data association — single perfect track.
