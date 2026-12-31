# TripGuard（「行程防崩盾」）— Mathematical Model & Verification Spec

> **Contract Version**: `1.0.0` (Phase 1 Locked)  
> **Numerical Verification**: Executed in-memory by GPT-6.3-Astra (`session id: 01a2cb29-d3aa-7021-8543-d1ff19776e1c`) on Python `3.13.16` + NumPy `2.5.5` + SQLite `3.50.4`: **4/4 Golden Cases**, **400/400 randomized stress scenarios (`seed=20261231`)**, **300/300 exhaustive two-timetable path enumerations** (max PMF error `2.33e-15`, max conservation error `6.66e-16`), and Monte Carlo `N=20,000` cross-check (max Golden prob error `0.006613`, max Stress prob error `0.011350`, both `< 0.015`).

---

## 1. Time Grid & Probability State Representation

Let $T_0 = \texttt{origin\_at}$ be an immutable minute-aligned UTC origin timestamp. Any minute-aligned timestamp $T$ maps to an integer minute index:

$$i(T) = \frac{T - T_0}{60\text{ s}} \in \mathbb{Z}, \qquad \mathcal{T} = \{0, 1, \dots, G\}$$

where $G = i(\texttt{horizon\_at}) \in [1, 43200]$ (Golden Cases use $G = 720$).

For each leg $\ell \in \{0, \dots, L\}$ and latent disruption regime $k \in \{0, \dots, 4\}$, the engine maintains:
- Active arrival PMF $p_{\ell,k}(t) = P(A_\ell = t, \text{active} \mid Z = k, \mathcal{O})$ for $t \in \{0, \dots, G\}$,
- Absorbing stranding mass $s_{\ell,k} = P(\text{STRANDED by leg }\ell \mid Z = k, \mathcal{O})$,
- Separate diagnostic `horizon_overflow_prob` tracking the portion of $s_{\ell,k}$ caused by arrival time exceeding $G$.

**Conservation Law (Invariant D1):**

$$\sum_{t=0}^{G} p_{\ell,k}(t) + s_{\ell,k} = 1, \qquad p_{\ell,k}(t) \ge 0,\; s_{\ell,k} \ge 0$$

At $\ell = 0$ with known start minute $a_0 = i(\texttt{now})$ (or `origin_at` when starting at $0$): $p_{0,k}(t) = \mathbf{1}(t = a_0),\; s_{0,k} = 0$. Never silently truncate or renormalize mass past $G$; all overflow mass transfers into $s_{\ell,k}$.

---

## 2. Continuous-Leg Propagation (`metro`, `taxi`, `walk`, `security`, `transfer`)

Let $f_{\ell,k}(d)$ be the conditional integer-minute duration PMF ($d \ge 0$).

1. **Optional earliest start (`start_after` $= b$)**: Shift incoming mass before convolution:
   $$\widetilde{p}_{\ell-1,k}(t) = \sum_{a=0}^{G} p_{\ell-1,k}(a)\,\mathbf{1}(t = \max(a, b))$$
2. **Exact discrete convolution**:
   $$u_{\ell,k} = \widetilde{p}_{\ell-1,k} * f_{\ell,k}, \qquad p_{\ell,k}(t) = u_{\ell,k}(t)\;\;(0 \le t \le G), \qquad s_{\ell,k} = s_{\ell-1,k} + \sum_{t > G} u_{\ell,k}(t)$$
3. **Known physical additive delay $\delta$**: $f_{\ell,k}^{\text{updated}}(d) = f_{\ell,k}(d - \delta)$ (applied once to that leg; survives $\kappa = 0$).
4. **In-motion censored progress observation (`PositionEvent(status="moving")`)**:
   If the leg started at $b$ and has not completed by time $t$ ($e = t - b > 0$), the survival likelihood is $S_k(e) = \sum_{d > e} f_{\ell,k}(d)$ and the remaining duration PMF is:
   $$P(R = r \mid D > e, Z = k) = \frac{f_{\ell,k}(e + r)}{S_k(e)}, \qquad r \ge 1$$
   For sequential progress observations $e_1 < e_2$ on the same leg, update the Bayesian posterior by the conditional likelihood ratio $S_k(e_2) / S_k(e_1)$ so earlier survival evidence is never double-counted.
5. **Completed leg (`PositionEvent(status="finished")`)**: Fixes arrival mass to a point mass at `event.at` and supplies likelihood $f_{\ell,k}(e)$ (or $f_{\ell,k}(e) / S_k(e_{\text{prev}})$ if previously observed moving).

---

## 3. Discrete-Timetable Scheduled-Leg Propagation (`hsr`, `flight`)

A scheduled leg consists of an ordered sequence of services $j = 0, 1, \dots, M$ (primary $j=0$ plus automatic fallbacks $j \ge 1$), strictly increasing in `scheduled_departure` $d_j$:
- `check_in_cutoff` $u_j \le d_j$, `boarding_close` $v_j \le d_j$, `scheduled_arrival` $b_j > d_j$,
- Effective inclusive cutoff: $c_j = \min(u_j, v_j)$ (arriving at $a \le c_j$ is eligible; $a = c_j + 1$ misses service $j$!),
- Seat availability probability $q_j \in (0, 1]$ (held primary ticket uses $q_0 = 1$; fallbacks may have $q_j < 1$),
- Fare $P_j$, automatic fallback supplement $B_j$, and conditional departure-to-arrival delay PMF $g_{j,k}(d)$.

*(Phase 1 modeling assumption: departure delay shifts arrival by the same minute offset and does not automatically reopen a closed check-in/boarding gate.)*

### 3.1 Exact Discontinuous Cutoff & Fallback Selection

For incoming arrival minute $a$, let $e_j(a) = \mathbf{1}(a \le c_j)$. The probability of boarding service $j$ and the probability of exhausting all services are:

$$w_j(a) = e_j(a)\,q_j \prod_{m < j}\big(1 - e_m(a)\,q_m\big), \qquad w_\bot(a) = \prod_{j=0}^{M}\big(1 - e_j(a)\,q_j\big)$$

satisfying $\sum_{j=0}^{M} w_j(a) + w_\bot(a) = 1$ identically. Let $m_{j,k} = \sum_{a=0}^{G} p_{\ell-1,k}(a)\,w_j(a)$. Then:

$$p_{\ell,k}(t) = \sum_{j=0}^{M} m_{j,k}\,g_{j,k}(t - b_j), \qquad s_{\ell,k} = s_{\ell-1,k} + \sum_{a=0}^{G} p_{\ell-1,k}(a)\,w_\bot(a) + \sum_{j=0}^{M} m_{j,k} \sum_{d:\, b_j + d > G} g_{j,k}(d)$$

Expected fallback supplement inside regime $k$ is $\sum_{j=0}^{M} m_{j,k}\,B_j$.

### 3.2 Reference O($G \cdot M$) NumPy Implementation

```python
def propagate_scheduled(p, stranded, services, horizon):
    residual = p.copy()
    out = np.zeros(horizon + 1, dtype=np.float64)
    expected_supplement = 0.0
    horizon_overflow = 0.0
    service_masses = []

    for svc in services:
        c = svc.cutoff
        a = svc.arrival
        q = svc.seat_probability
        eligible = residual[:max(0, min(c + 1, horizon + 1))]
        boarded = float(q * eligible.sum())
        eligible *= (1.0 - q)

        delay = svc.delay_pmf
        n = max(0, horizon + 1 - a)
        if n > 0 and a <= horizon:
            visible = delay[:n]
            out[a:a + len(visible)] += boarded * visible
        ov = float(boarded * delay[n:].sum()) if n < len(delay) else 0.0
        stranded += ov
        horizon_overflow += ov
        expected_supplement += boarded * svc.supplement
        service_masses.append(boarded)

    stranded += float(residual.sum())
    assert abs(out.sum() + stranded - 1.0) < 1e-12
    return out, stranded, expected_supplement, horizon_overflow, service_masses
```

**Monotonicity Qualification (Verified in `CAS-04`)**: For well-ordered timetables where earlier services have stochastically no-worse arrivals, delaying arrival weakly lowers $p_{\text{on}}$ and relaxing cutoffs weakly raises $p_{\text{on}}$. Under a first-feasible-service policy with an overtaking later express service (e.g., slow service arrives at $66$, later express arrives at $49$, deadline $50$), missing the slow service can legitimately increase $p_{\text{on}}$; the engine preserves this exact behavior.

---

## 4. Correlated Hub/Weather Latent Factor ($Z$, $\kappa \in [0, 1]$) & Bayesian Posterior

### 4.1 Five Severity Regimes & Default Prior

Regimes $k \in \{0, 1, 2, 3, 4\}$ represent `("calm", "mild", "moderate", "severe", "extreme")` with default prior:

$$\pi_0 = (0.50,\; 0.25,\; 0.13,\; 0.08,\; 0.04)$$

Standardized severity scores $z_k = (k - \bar{x}) / \sigma_x$ are $(-0.797540, +0.078878, +0.955295, +1.831713, +2.708131)$ with weighted mean $0$ and weighted variance $1$.

### 4.2 Marginal-Preserving Coupling Transform ($\kappa \in [0, 1]$)

Given any full-strength conditional PMF table $R_{\ell,k}(d)$ over regimes $k=0,\dots,4$, define its prior-weighted marginal $\bar{R}_\ell(d) = \sum_{k=0}^{4} \pi_0(k)\,R_{\ell,k}(d)$. The $\kappa$-coupled conditional PMF is:

$$f_{\ell,k}^{(\kappa)}(d) = (1 - \kappa)\,\bar{R}_\ell(d) + \kappa\,R_{\ell,k}(d)$$

Exact mathematical properties:
1. **Exact marginal preservation**: $\sum_k \pi_0(k)\,f_{\ell,k}^{(\kappa)}(d) = \bar{R}_\ell(d)$ for every $\kappa \in [0, 1]$.
2. **Exact independence at $\kappa = 0$**: $f_{\ell,k}^{(0)}(d) = \bar{R}_\ell(d)$ for all $k$, so Bayesian posterior equals $\pi_0$ identically and all legs propagate independently.
3. **Exact cross-leg covariance scaling**: For two conditionally independent durations $D_i, D_j$ with full-strength regime means $\mu_{i,k}, \mu_{j,k}$, $\operatorname{Cov}(D_i, D_j) = \kappa^2 \operatorname{Cov}_{\pi_0}(\mu_{i,Z}, \mu_{j,Z})$.

### 4.3 Log-Space Bayesian Posterior & Mixture Propagation

For distinct conditionally independent observations $\mathcal{O} = \{o_i\}$ with coupled likelihoods $L_i(k) = P(O_i = o_i \mid Z = k, \kappa)$:

$$\pi_{\mathcal{O}}(k) = \frac{\pi_0(k) \prod_i L_i(k)}{\sum_j \pi_0(j) \prod_i L_i(j)}$$

Compute in log-space (`log_w = log(prior) + sum(log(L_i))`, subtract `max(log_w)` before `exp`).
- If all regimes assign equal positive likelihood (e.g. $\kappa = 0$), return an exact copy of the incoming prior.
- If $\max_k \log w_k = -\infty$ (zero probability under every regime), raise `ImpossibleObservation` (`422 IMPOSSIBLE_OBSERVATION`).
- **Critical**: Propagate the entire multi-leg cascade *inside each regime $k$ separately*, and mix only at the end:
  $$P(A_{\text{final}} = t \mid \mathcal{O}) = \sum_{k=0}^{4} \pi_{\mathcal{O}}(k)\,p_{L,k}(t), \qquad P(\text{stranded} \mid \mathcal{O}) = \sum_{k=0}^{4} \pi_{\mathcal{O}}(k)\,s_{L,k}$$

---

## 5. Downstream Commitments, Tiered Fee Schedules & Loss Accounting

### 5.1 Outcome Partition

For any travel policy (including possible intentional trip abandonment $p_{\text{abort}}$):

$$p_{\text{on}} = \sum_{t \le T_{\text{meet}}} p_L(t), \qquad p_{\text{strand}} = s_L, \qquad p_{\text{late}} = 1 - p_{\text{on}} - p_{\text{strand}} - p_{\text{abort}}$$

with $p_{\text{on}} + p_{\text{late}} + p_{\text{strand}} + p_{\text{abort}} = 1$. Intentional abandonment (`p_abort > 0`) is NEVER presented as successful arrival even though `p_strand == 0`.

### 5.2 Tiered Fee Schedules (Integer Fen Arithmetic)

Let $m = d_{\text{scheduled}} - t$ be whole minutes before original scheduled departure, and $p$ be fare in integer fen ($1\text{ CNY} = 100\text{ fen}$).

1. **12306 HSR Refund (`HSR_12306_REFUND`)**:
   - $m \ge 11520$ (8d): `0%`
   - $2880 \le m < 11520$ (48h–8d): `5%` (`500` bps)
   - $1440 \le m < 2880$ (24h–48h): `10%` (`1000` bps)
   - $0 < m < 1440$ (<24h): `20%` (`2000` bps)
   - $m \le 0$: ordinary pre-departure refund unavailable.
   - Rounding: floor to `50` fen increments with `200` fen (¥2) minimum, capped at ticket fare $p$:
     $$F_{\text{rail}}(p, r) = \begin{cases} 0 & r=0 \text{ or } p=0 \\ \min\!\left(p,\; \max\!\left(200,\; 50\left\lfloor \frac{pr}{500000} \right\rfloor\right)\right) & \text{otherwise} \end{cases}$$
2. **12306 HSR Change (`HSR_12306_CHANGE`)**:
   - $\ge 48\text{h}$ before departure OR same/earlier travel date before departure: `0%`
   - Later date, 24h–48h before departure: `5%`; later date, $<24\text{h}$: `15%`
   - Post-departure (standalone pricing helper): same-day `0%`, later date `40%`; planner closes ordinary pre-departure intervention at `lock_at`.
   - Formula: $F_{\text{change}} = F_{\text{pct}}(\min(P, P')) + F_{\text{rail}}(\max(P - P', 0))$ where $F_{\text{pct}}$ uses 50-fen flooring without the ¥2 refund minimum.
   - *(Note: Case A models an additional simulated backup-inventory price markup step at 2h and 30m before departure via `RebookOption.markups`, separate from official 12306 change fees.)*
3. **Illustrative Domestic Airline (`AIR_DEMO_V1`)**:
   - $m > 4320$: `5%`; $1440 < m \le 4320$: `15%`; $240 < m \le 1440$: `30%`; $120 < m \le 240$: `50%`; $0 < m \le 120$: `80%`; $m \le 0$: unavailable.
   - Half-up rounding to 1 fen: $F_{\text{air}}(p, r) = \left\lfloor \frac{pr + 5000}{10000} \right\rfloor$.
4. **Hotel Free-Cancellation Cliff**:
   $$h(t) = H \cdot \mathbf{1}(t \ge T_{\text{hotel}})$$
   (Exclusive deadline: free at $T_{\text{hotel}} - 1$, full penalty $H$ at $T_{\text{hotel}}$.)

### 5.3 Action Loss Accounting (Exact Single-Counting)

Let $P$ = original ticket fare, $L$ = late meeting loss, $L_s$ = strand meeting loss, $L_a$ = abort meeting loss, $C_s$ = overnight stranding cost, $H$ = hotel penalty, $X$ = proactive hotel replacement premium, $B$ = expected automatic fallback supplements, $C_f$ = feeder-switch premium.

| Action / Strategy | Expected Total Loss $J$ (`expected_loss_cny`) |
|---|---|
| `HOLD_FOREVER` ($K$) | $B + L p_{\text{late}} + (L_s + C_s + P + H)\,p_{\text{strand}}$ |
| `REBOOK_BACKUP` ($R$) at $t$ | $F_{\text{rebook}}(t) + \Delta P(t) + B' + L p'_{\text{late}} + (L_s + C_s + P + H)\,p'_{\text{strand}}$ *(cross-mode flight→HSR uses $F_{\text{refund}}(t) + P_{\text{HSR}} - P_{\text{flight}}$)* |
| `SWITCH_FEEDER` ($F$) at $t$ | $C_f + B_f + L p_{f,\text{late}} + (L_s + C_s + P + H)\,p_{f,\text{strand}}$ |
| `CANCEL_DOWNSTREAM` ($X$) at $t < T_{\text{hotel}}$ | $B + L p_{\text{late}} + (L_s + C_s + P + h(t))\,p_{\text{strand}} + X(1 - p_{\text{strand}})$ |
| `ABORT_MIN_LOSS` ($A$) at $t$ | $L_a + F_{\text{refund}}(t) + h(t)$ *(where $F_{\text{refund}}(t) = P - R(t)$ is unrecovered ticket fee; `wasted_ticket_cny = 0`)* |

- `expected_cash_loss_cny` equals `expected_loss_cny - meeting_cny`.
- `sum(LossBreakdown) == expected_loss_cny` within `1e-9` CNY.

---

## 6. Tiered Fee-Cliff Optimal Stopping DP & Pareto Frontier

### 6.1 Decision Epochs

Build sorted unique minutes within $[\texttt{now}, d_0]$:

$$\mathcal{E} = \{t_0\} \cup \bigcup_{b \in \mathcal{B}} \{b - 1, b, b + 1\} \cup \{t_{\text{signal}}\}$$

where $\mathcal{B}$ collects all refund/change fee cliff minutes, `RebookOption.markups`, `hotel_free_cancel_deadline`, `lock_at`, feeder `start_after`, cutoffs, and primary departure $d_0$. For $t \ge \texttt{lock\_at}$, only `HOLD_FOREVER` remains feasible.

### 6.2 Information Revelation & Bellman Backward Induction

When future signal $Y$ arrives at epoch $t_n$ with coupled likelihood $L_y(k)$, predictive branch probabilities and updated posteriors are:

$$P(Y = y \mid x_n) = \sum_{k=0}^{4} \pi_n(k)\,L_y(k), \qquad \pi_{n+1}^{(y)}(k) = \frac{\pi_n(k)\,L_y(k)}{P(Y = y \mid x_n)}$$

(Omit zero-probability branches; reject trees with $> 4,096$ positive-probability leaves with `422 MODEL_TOO_LARGE`.)

Bellman recurrence over outcome vectors $v = (J, p_{\text{on}}, p_{\text{late}}, p_{\text{strand}}, p_{\text{abort}})$:

$$V_H(x_H) = \min_{a \in \mathcal{A}_{\text{stop}}(x_H)} J_a(x_H), \qquad Q_n(H, x_n) = \sum_y P(y \mid x_n)\,V_{n+1}(T(x_n, y)), \qquad V_n(x_n) = \min_{a \in \mathcal{A}(x_n)} Q_n(a, x_n)$$

**Deterministic Tie-Breaking (within `1e-9` CNY)**:
`HOLD_FOREVER > REBOOK_BACKUP > SWITCH_FEEDER > ABORT_MIN_LOSS > CANCEL_DOWNSTREAM > HOLD`.
*(Ensures an immediate action is never pointlessly deferred when waiting has identical value.)*

**Strict Value-of-Information Theorem**: Waiting until before a cliff strictly beats both static baselines (`HOLD_FOREVER` and `REBOOK_BACKUP`) iff information is *actionable*: $P(K(Y) > R(Y)) > 0$ AND $P(R(Y) > K(Y)) > 0$. (Verified via counterexample: raising Case A's backup premium to ¥1,200 collapses strict gain to ¥0.00.)

### 6.3 Exact `decision_cliff_at` ($t^*$) & Recommendation Mapping

For each epoch $t$, let $W(t)$ be the expected optimal loss if commitment is **forcibly deferred** until at least $t$ (receiving all intervening signals normally). Let $b$ be the earliest still-reachable boundary where $\Delta_b = W(b) - W(b - 1) > 10^{-9}$ CNY. Then:

$$\texttt{decision\_cliff\_at} = b - 1 \quad (\text{or } \texttt{null} \text{ if no such } b \text{ exists})$$

| Optimal Bellman Root Action | Locked `Recommendation` Enum |
|---|---|
| `HOLD` with non-null `decision_cliff_at` | `HOLD_UNTIL_CLIFF` |
| `HOLD` with `decision_cliff_at is None`, or `HOLD_FOREVER` | `HOLD` |
| `REBOOK_BACKUP` | `REBOOK_NOW` |
| `SWITCH_FEEDER` | `SWITCH_FEEDER` |
| `CANCEL_DOWNSTREAM` | `CANCEL_DOWNSTREAM` |
| `ABORT_MIN_LOSS` | `ABORT_MIN_LOSS` |

### 6.4 Exact Multi-Objective Pareto Frontier

Minimize $u_a = (J_a, -p_{\text{on},a}, p_{\text{strand},a})$ over all deterministic candidate policies (immediate commitments + Cartesian product of non-dominated child policies at signal nodes, deduplicated within `1e-9` CNY and `1e-12` prob). Policy $a$ dominates $b$ ($a \prec b$) iff $\forall i,\; u_{a,i} \le u_{b,i}$ and $\exists i,\; u_{a,i} < u_{b,i}$.

---

## 7. Four Canonical Golden Demo Cases (Locked Fixtures)

All four cases use `timezone = "Asia/Shanghai"`, default prior $\pi_0 = (0.50, 0.25, 0.13, 0.08, 0.04)$, and $G = 720$ minutes. All offsets are minutes from local `origin_at` on `2026-12-31`.

### 7.1 Scenario Constants

| Parameter | Case A (`case_a_fee_cliff_window`) | Case B (`case_b_correlated_hub_flip`) | Case C (`case_c_feeder_rescue`) | Case D (`case_d_stranding_min_loss`) |
|---|---:|---:|---:|---:|
| Local `origin_at` (`now = origin_at`) | `06:00` | `09:00` | `08:00` | `21:00` |
| Coupling $\kappa$ | `0.94` | `0.78` | `0.60` | `0.95` |
| Primary scheduled departure $d_0$ | `210` | `135` | `80` | `55` |
| Intervention `lock_at` / feeder `start_after` | `181` | `20` | `1` | `12` |
| `hard_meeting_deadline` | `525` | `370` | `258` | `204` |
| `hotel_free_cancel_deadline` | `155` | `18` | `45` | `10` |
| Original fare $P$ (¥) | `600` | `800` | `600` | `525` |
| Hotel penalty $H$ (¥) | `480` | `360` | `350` | `680` |
| Late / Strand / Abort meeting loss (¥) | `1050` | `1200` | `920` | `900` |
| Overnight cost $C_s$ (¥) | `600` | `650` | `500` | `600` |
| Hotel replacement premium $X$ (¥) | `330` | `310` | `270` | `300` |
| Base replacement fare delta (¥) | `+140` *(markups: `at=90 -> +200`, `at=180 -> +380`, total +340/+520)* | `-50` *(flight ¥800 → HSR ¥750)* | `+240` | `+90` |
| Taxi switch premium $C_f$ (¥) | — | — | `65` | — |

### 7.2 Full-Strength Conditional Event Probabilities $B(a, b; r)$

$B(a, b; r)$ places probability $r_k$ on value $b$ and $1 - r_k$ on value $a$ in regime $k$ (before applying the $\kappa$-coupling transform).

| Table ID | `calm` | `mild` | `moderate` | `severe` | `extreme` |
|---|---:|---:|---:|---:|---:|
| `RAIL` | `0.008` | `0.015` | `0.025` | `0.060` | `0.110` |
| `TAXI` | `0.020` | `0.040` | `0.080` | `0.180` | `0.350` |
| `AIR` | `0.010` | `0.050` | `0.270` | `0.900` | `0.995` |
| `DISRUPTED` | `0.005` | `0.040` | `0.360` | `0.950` | `1.000` |
| `A_SIGNAL` | `0.003` | `0.025` | `0.420` | `0.970` | `0.990` |
| `B_OBS22` | `0.002` | `0.008` | `0.040` | `0.780` | `0.960` |
| `C_OBS18` | `0.130` | `0.200` | `0.300` | `0.400` | `0.500` |
| `D_OBS55` | `0.001` | `0.005` | `0.020` | `0.550` | `0.920` |
| `D_TRANSFER` | `0.480` | `0.690` | `0.800` | `0.980` | `0.995` |

### 7.3 Continuous Legs, Observations & Signals

| Case | Feeder Leg (`start_after = lock_at`) | Security | Final Connector | Configured Signals / Live Observations |
|---|---|---|---|---|
| **A** | `walk/metro`: `{5: 0.80, 9: 0.17, 14: 0.03}`, `start_after=181` | `4` min | $B(20, 38; \text{TAXI})$ | Future signal `warn` at `t=89` with law $B(0, 1; \text{A\_SIGNAL})$ |
| **B** | `metro`: `{30: 0.78, 54: 0.20, 69: 0.02}`, `start_after=20` | `12` min | $B(20, 45; \text{TAXI})$ | Live obs at `t=0`: signal `hub_obs22=1` with law $B(0, 1; \text{B\_OBS22})$ |
| **C** | `metro`: `{32: 0.22, 40: 0.60, 63: 0.18}`, `start_after=1`; switch option `taxi`: $B(33, 61; \text{TAXI})$, `extra_cny=65` | `10` min | $B(18, 31; \text{TAXI})$ | Live obs at `t=0`: signal `metro_obs18=18` with `add_to_leg_id="feeder"`, law $B(0, 18; \text{C\_OBS18})$ *(adds +18m to metro, not taxi)* |
| **D** | `transfer`: $B(21, 46; \text{D\_TRANSFER})$, `start_after=12` | `6` min | $B(14, 36; \text{TAXI})$ | Live obs at `t=0`: signal `storm_obs55=1` with law $B(0, 1; \text{D\_OBS55})$ |

### 7.4 Scheduled Services

HSR departure = `cutoff + 15`; Flight departure = `cutoff + 40`; `check_in_cutoff = cutoff`; `boarding_close = departure - 5`.

| Case | Role | Mode | Cutoff | Arrival | $q$ | Supplement (¥) | Delay Law |
|---|---|---|---:|---:|---:|---:|---|
| **A** | Primary | `hsr` | `195` | `465` | `1.00` | `0` | $B(0, 85; \text{DISRUPTED})$ |
| **A** | Auto fallback | `hsr` | `245` | `550` | `0.70` | `90` | $B(0, 30; \text{RAIL})$ |
| **A** | Proactive rebook | `hsr` | `225` | `490` | `1.00` | `0` | $B(0, 48; \text{RAIL})$ |
| **B** | Primary | `flight` | `95` | `235` | `1.00` | `0` | $B(0, 150; \text{AIR})$ |
| **B** | Auto fallback | `flight` | `145` | `390` | `0.62` | `110` | $B(0, 120; \text{AIR})$ |
| **B** | Proactive rebook | `hsr` | `130` | `330` | `1.00` | `0` | $B(0, 50; \text{RAIL})$ |
| **C** | Primary | `hsr` | `65` | `195` | `1.00` | `0` | $B(0, 36; \text{RAIL})$ |
| **C** | Auto fallback | `hsr` | `115` | `275` | `0.65` | `100` | $B(0, 30; \text{RAIL})$ |
| **C** | Proactive rebook | `hsr` | `95` | `225` | `1.00` | `0` | $B(0, 36; \text{RAIL})$ |
| **D** | Primary | `hsr` | `40` | `178` | `1.00` | `0` | $B(0, 70; \text{DISRUPTED})$ |
| **D** | Auto fallback | `hsr` | `52` | `202` | `0.45` | `60` | $B(0, 60; \text{DISRUPTED})$ |
| **D** | Proactive rebook | `hsr` | `55` | `207` | `1.00` | `0` | $B(0, 40; \text{DISRUPTED})$ |

### 7.5 Locked Regression Targets (`GOLDEN_EXPECTED`)

| Case | Recommendation | `decision_cliff_at` Offset | `expected_loss_cny` | `on_time_prob` | `strand_prob` | `abort_prob` | Key Headline |
|---|---|---:|---:|---:|---:|---:|---|
| **A** | `HOLD_UNTIL_CLIFF` | `89` (`07:29`) | `159.174138` | `0.88563687` | `0.00738405` | `0.0` | Beats Hold (`¥227.05`) by `¥67.88` & Panic Rebook (`¥220.12`) by `¥60.95` |
| **B** | `REBOOK_NOW` | `14` (`09:14`) | `596.925030` | `0.79422914` | `0.0` | `0.0` | Severe+extreme posterior jumps `12.0% -> 74.77%`; flips $\kappa=0$ Hold (`¥744.20` true loss) to Rebook (`+¥147.28` saved) |
| **C** | `SWITCH_FEEDER` | `0` (`08:00`) | `173.244017` | `0.92661915` | `0.02490266` | `0.0` | Taxi (`¥65`) lifts on-time `+70.72 pp` (`21.94% -> 92.66%`), saves `¥991.44` vs metro & `¥88.88` vs rebook |
| **D** | `ABORT_MIN_LOSS` | `9` (`21:09`) | `1005.000000` | `0.0` | `0.0` | `1.0` | Salvages `¥680` hotel + `¥420` HSR refund (`¥1,100`), cutting expected loss by `¥1,567.18` vs Hold (`¥2,572.18`) |

Regression tolerances: `MASS_ATOL = 1e-12`, `GOLDEN_PROB_ATOL = 1e-8`, `GOLDEN_COST_ATOL = 1e-6`, `MC_PROB_ATOL = 0.015`, `DECISION_TIE_ATOL_CNY = 1e-9`.

---

## 8. Reproducible Synthetic Benchmark Suite (`seed=20261231`)

*(Qualification: Benchmarks evaluate synthetic data generated under the specified model to verify exactness and decision calibration; they do not claim real-world commercial savings.)*

### 8.1 Baselines
1. **`naive_linear_sum`**: Replaces each scheduled leg with continuous duration $D_{\text{naive}} = (b_0 - c_0) + D_0$, ignoring cutoff cliffs and fallback/stranding mechanics.
2. **`independent_kappa_0`**: Evaluates exact cascade with $\kappa = 0$ (no hub spillover).
3. **`hold_forever` & `panic_rebook_now`**: Static commitment baselines vs `fee_cliff_optimal_stopping`.

### 8.2 Verified Quantitative Results (`N = 20,000` MC, 400 Stress Scenarios)

| Cohort | Model | Mean Loss (¥) | Mean On-Time | Brier ↓ | $\text{ECE}_{10}$ ↓ | Mean Saving vs Hold |
|---|---|---:|---:|---:|---:|---:|
| Golden (4) | `naive_linear_sum` | `445.79` *(miscalibrated)* | `56.20%` | `0.298388` | `0.202281` | — |
| Golden (4) | `independent_kappa_0` | — | — | `0.212513` | `0.170834` | — |
| Golden (4) | `hold_forever` (exact) | `1,177.03` | `36.01%` | `0.149768` | `0.002497` | `¥0.00` |
| Golden (4) | `panic_rebook_now` (exact) | `941.80` | — | — | — | `¥235.23` |
| Golden (4) | **`fee_cliff_optimal_stopping`** | **`483.59`** | — | **`0.149768`** | **`0.002497`** | **`¥693.45` (-58.91%)** |
| Stress (400) | `naive_linear_sum` | `349.80` *(25.13 pp error)* | `67.24%` | `0.323030` | `0.251371` | — |
| Stress (400) | `independent_kappa_0` policy | `519.20` *(82/400 flips)* | — | `0.193141` | `0.095648` | `¥528.87` |
| Stress (400) | `hold_forever` (exact) | `1,048.07` | `42.11%` | `0.162364` | `0.000287` | `¥0.00` |
| Stress (400) | `panic_rebook_now` (exact) | `1,027.61` | — | — | — | `¥20.46` |
| Stress (400) | **`fee_cliff_optimal_stopping`** | **`498.25`** | — | **`0.162364`** | **`0.000287`** | **`¥549.82` (0/400 worse)** |

### 8.3 Deterministic 400-Scenario Stress Generator

```python
rng = np.random.default_rng(20261231)
for j in range(400):
    base = golden_cases[j % 4]
    k_pct, shift, loss, premium, hotel, taxi = map(
        int,
        rng.integers([25, -25, 400, 50, 0, 35], [101, 26, 1801, 301, 901, 131]),
    )
    # kappa = k_pct / 100, meet += shift, late=strand=abort=loss,
    # delta += premium - 100, hotel_penalty=hotel, taxi_extra=taxi
```

---

## 9. Verification Invariant Matrix (`CAS-01..API-02`)

Every test ID below MUST appear in Phase 2 `pytest` test names/markers:

| ID | Invariant | Acceptance Condition | Owner |
|---|---|---|---|
| `CAS-01` | D1 | Continuous convolution conserves mass (`< 1e-12`), including horizon overflow diagnostic | `tg-backend` |
| `CAS-02` | D1, D2 | Cutoff equality (`a == c`), 1-min miss (`a == c+1`), and sold-out fallback match closed-form math | `tg-backend` |
| `CAS-03` | D1 | Multi-timetable cascade with stochastic transfer matches exhaustive path enumeration (`< 1e-12`) | `tg-backend` |
| `CAS-04` | D2 | Ordered-timetable monotonicity AND overtaking express counterexample both hold | `tg-backend` |
| `BAY-01` | D3 | $\kappa = 0$ leaves posterior equal to prior and matches independent marginal propagation | `tg-backend` |
| `BAY-02` | D3 | Case B +22m evidence yields `0.747721` severe+extreme posterior and flips Hold → Rebook | `tg-backend` |
| `BAY-03` | D2, D3 | Log-space stability (1,000 tiny likelihoods), `422 IMPOSSIBLE_OBSERVATION`, censored survival ratio | `tg-backend` |
| `DP-01` | D4 | 12306 HSR refund/change, `AIR_DEMO_V1`, and hotel `-1/0/+1` minute boundary & fen rounding exact | `tg-backend` |
| `DP-02` | D2, D4 | Case A optimal stopping (`¥159.17`) strictly beats Hold & Panic and matches exhaustive tree | `tg-backend` |
| `DP-03` | D4 | Across 400 stress scenarios (`seed=20261231`), optimal DP is worse than best baseline `0/400` times | `tg-backend` |
| `DP-04` | D4 | Pareto frontier correctness, Case C taxi rescue, Case D abort accounting, zero-VOI counterexample | `tg-backend` |
| `CON-01` | D5 | All reads and `persist=False` previews leave repository unchanged | `tg-backend` |
| `CON-02` | D5 | Stale `(revision, state_seq)` returns `409 PLAN_CONFLICT`; conflicting duplicate `event_id` returns `409 DUPLICATE_EVENT`; identical `event_id` replay is idempotent | `tg-backend` |
| `CON-03` | D5 | Concurrent SQLite CAS writers admit exactly one writer per `(revision, state_seq)` | `tg-backend` |
| `GND-01` | D6 | Every numeric claim in `/api/agent/chat` resolves via RFC 6901 `Evidence` pointer to the bound `snapshot_id` | `tg-agent` |
| `GND-02` | D6 | Stale stored recommendation (`based_on_state_seq != state_seq`) is recomputed before presenting | `tg-agent` |
| `GND-03` | D6 | Preview/simulated actions never claim an actual commercial ticket booking/cancellation occurred | `tg-agent` |
| `MCP-01` | D6 | Strict MCP `2025-11-25` handshake (`initialize` → `notifications/initialized` → `tools/list` returns exactly 7 tools; pre-init `tools/call` rejected) | `tg-agent` |
| `MCP-02` | D5, D6 | `report_disruption` & `replan` default `persist=false` and reject incomplete CAS / invalid source combos | `tg-agent` |
| `MCP-03` | D6 | MCP `structuredContent` matches HTTP DTO identically; business errors return `isError=true` with error envelope | `tg-agent` |
| `API-01` | D5, D6 | All 10 HTTP routes, frozen DTO validation, UTC normalization, CORS localhost, and error envelopes pass | `tg-backend` |
| `API-02` | D6 | `/api/agent/chat` JSON/SSE equivalence, strictly increasing SSE IDs, UTF-8 byte-split decoding, single terminal event | `tg-agent` + `tg-frontend` |
