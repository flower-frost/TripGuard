# TripGuard（「行程防崩盾」）— System Architecture

> **Contract Version**: `1.0.0` (Phase 1 Locked)  
> **Co-Designed & Numerically Verified With**: GPT-6.3-Astra (`session id: 01a2cb29-d3aa-7021-8543-d1ff19776e1c`)  
> **Target Runtime**: Python `3.13.16`, `uv`, FastAPI, Pydantic v2 (`>=2.9`), NumPy (`>=2.0`), SQLite 3, Zero-Build Vanilla ES6 SPA

---

## 1. System Overview & Architectural Topology

TripGuard has **one authoritative pure-NumPy probabilistic engine**, **one authoritative versioned plan store**, and **three thin interfaces** (HTTP JSON/SSE, Agent Copilot, and MCP `2025-11-25` stdio) backed by a single narrow protocol (`TripGuardServiceProtocol`).

```text
┌──────────────────────────────────────────────────────────────────────┐
│                   TripGuard Zero-Build Vanilla ES6 SPA               │
│  Timeline · Risk PMF · Fee-Cliff Curve · Pareto Frontier · Copilot   │
│  Native fetch · ReadableStream SSE · Inline SVG · Zero CDN/Node deps │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │ HTTP JSON + text/event-stream (SSE)
┌─────────────────────────────────▼────────────────────────────────────┐
│                       FastAPI Application (main.py)                  │
│  CORS (localhost) · Lifespan (SQLite + ThreadPool) · Error Envelopes │
│  /api/* Backend Router · /api/agent/* Late-Imported · / StaticFiles  │
└───────────────┬─────────────────────────────────┬────────────────────┘
                │                                 │
                │                        ┌────────▼──────────────┐
                │                        │  Agent Orchestrator   │
                │                        │  Zero-Hallucination   │
                │                        │  Evidence Grounding   │
                │                        └────────┬──────────────┘
                │                                 │
                │                ┌────────────────┤
                │                │  MCP 2025-11-25 / stdio (`tripguard-mcp`)
┌───────────────▼────────────────▼────────────────▼────────────────────┐
│                       TripGuardServiceProtocol                       │
│  list_scenarios · get_scenario · evaluate · compare · fee_cliff      │
│  report_disruption · replan · benchmark_summary                      │
├──────────────────────────────────────────────────────────────────────┤
│                    Pure Numerical Engine (engine/)                   │
│  1-min PMF Cascade · Bayesian Hub Latent Z · Fee-Cliff Stopping DP   │
│  Pareto Frontier · Reproducible Synthetic Benchmark (seed=20261231)  │
├──────────────────────────────────────────────────────────────────────┤
│               Storage & Concurrency Layer (storage/)                 │
│  Frozen DTOs · Deterministic snapshot_id · Atomic CAS (rev, seq)     │
│  Event ID Idempotency · SQLite (WAL) + In-Memory Mirror Repository   │
└──────────────────────────────────────────────────────────────────────┘
```

### 1.1 Dependency Direction Rule (Strictly Acyclic)

```text
frontend  ──► HTTP + SSE Contract (/api/*)
agent     ──► contracts.py + protocol.py  (NEVER imports engine/ or storage/ directly)
api       ──► contracts.py + protocol.py + service.py
service   ──► engine/ + storage/ + contracts.py + protocol.py
engine    ──► contracts.py + numpy/stdlib ONLY (ZERO FastAPI, SQLite, Agent, or LLM imports)
storage   ──► contracts.py + sqlite3/stdlib ONLY
```

---

## 2. Six Non-Negotiable Architectural Invariants (`D1`–`D6`)

All six invariants are **release-blocking** and mapped to automated acceptance tests (`CAS-01..API-02` in `docs/math_model.md` §10).

| ID | Invariant | Normative Requirement |
|---|---|---|
| **D1** | **Probability Conservation & Determinism** | Every continuous and scheduled transition preserves non-negative mass and $\lvert \sum_{t=0}^{G} p(t) + s - 1 \rvert < 10^{-12}$. Horizon overflow enters `STRANDED` explicitly (reported as `horizon_overflow_prob`); never silently truncate or renormalize. Core PMF math uses zero RNG; Monte Carlo validation uses `numpy.random.default_rng(20261231)`. All DTO floats enforce `allow_inf_nan=False`. |
| **D2** | **Temporal & Informational Causality + Exact Cutoffs/Cliffs** | All internal times are minute-aligned UTC `AwareDatetime` offsets from an immutable `origin_at` while retaining IANA `timezone` for display. Cutoffs (`min(check_in_cutoff, boarding_close)`) are inclusive (`a <= c_j`); `hotel_free_cancel_deadline` is exclusive (`t < T_hotel` is free). Actions never use future unobserved signals or future fee schedules; server-side evaluation binds every result to an immutable deterministic `snapshot_id`. |
| **D3** | **Consistent Latent-State Bayesian Inference** | One shared latent disruption regime $Z \in \{0,\dots,4\}$ governs each realization across legs. Marginal-preserving coupling $f_{\ell,k}^{(\kappa)} = (1-\kappa)\bar{R}_\ell + \kappa R_{\ell,k}$ guarantees exact marginal invariance at every $\kappa \in [0, 1]$ and exact prior invariance + independent propagation at $\kappa = 0$. Each physical observation updates the posterior once (using conditional survival ratios for sequential progress). |
| **D4** | **Optimal-Stopping & Financial Accounting Exactness** | Backward-induction DP minimizes modeled `expected_loss_cny` over feasible policies with deterministic tie-breaking (`1e-9` CNY tolerance). Every fee, fare delta, feeder premium, fallback supplement, hotel penalty, and wasted ticket is accounted for exactly once (`sum(LossBreakdown) == expected_loss_cny`). Cash loss (`expected_cash_loss_cny`) and utility-inclusive loss (`expected_loss_cny`) are reported separately. Monetary boundaries use integer fen (`Decimal` input). |
| **D5** | **Immutable DTOs, Atomic CAS & Event Idempotency** | All public DTOs are frozen Pydantic v2 models (`frozen=True`, `extra="forbid"`, `allow_inf_nan=False`) using `tuple` for nested sequences. Read and preview (`persist=False`) operations never mutate stored state. Persistent writes require atomic CAS on `(plan_id, expected_revision, expected_state_seq)` returning `409 PLAN_CONFLICT` on mismatch. Identical `(plan_id, event_id)` retries are idempotently replayed without incrementing `state_seq`; conflicting payloads for an existing `event_id` return `409 DUPLICATE_EVENT`. |
| **D6** | **Zero-Hallucination Agent Grounding & Strict MCP `2025-11-25`** | HTTP, Agent Copilot, and MCP stdio share identical service results and DTO shapes. Every numerical metric, probability, CNY amount, timestamp, or cliff emitted by `/api/agent/*` MUST trace via RFC 6901 JSON Pointer `Evidence` to a fresh engine `snapshot_id` (stale recommendations where `based_on_state_seq != state_seq` MUST be recomputed first). The `tripguard-mcp` stdio server enforces the strict `2025-11-25` handshake (`initialize` → `notifications/initialized` → `tools/list`/`tools/call`, rejecting pre-init tool calls) and exposes exactly 7 tools with `persist.default = false`. |

---

## 3. Strictly Disjoint Phase 2 Worker Ownership

Phase 2 executes three workers in parallel against this locked contract. **No two workers may write to the same file.**

| Worker | Exclusive Write Ownership | Read-Only Dependencies |
|---|---|---|
| **`tg-backend`** | `backend/tripguard/contracts.py`, `backend/tripguard/protocol.py`, `backend/tripguard/service.py`, `backend/tripguard/main.py`, `backend/tripguard/engine/**`, `backend/tripguard/storage/**`, `backend/tripguard/api/**`, `data/**`, `benchmarks/**`, `tests/backend/**` | `docs/**`, `pyproject.toml` |
| **`tg-agent`** | `backend/tripguard/agent/**`, `tests/agent/**` | `docs/**`, `backend/tripguard/contracts.py`, `backend/tripguard/protocol.py` |
| **`tg-frontend`** | `frontend/**`, `tests/frontend/**` | `docs/api_contract.md`, `docs/architecture.md` |
| **Coordinator / Phase 3** | Root `README.md`, cross-worker integration tests (`tests/integration/**`), packaging tweaks, final verification & GitHub delivery | All files |

### 3.1 Locked Module Tree

```text
TripGuard/
├── pyproject.toml                       # package: tripguard, script: tripguard-mcp
├── .gitignore
├── docs/
│   ├── architecture.md                  # THIS FILE (locked)
│   ├── math_model.md                    # Locked formulas, fixtures, benchmarks, test matrix
│   └── api_contract.md                  # Locked DTOs, protocol, HTTP/SSE, 7 MCP schemas
├── backend/tripguard/
│   ├── __init__.py
│   ├── contracts.py                     # Frozen Pydantic v2 DTOs & cross-field validators
│   ├── protocol.py                      # TripGuardServiceProtocol + domain exception hierarchy
│   ├── service.py                       # Concrete TripGuardService + ThreadPoolExecutor bridge
│   ├── main.py                          # FastAPI factory, lifespan, CORS, late agent hook, StaticFiles
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── pmf.py                       # 1-min grid utilities, convolution, mass assertions
│   │   ├── bayes.py                     # 5-regime Z model, marginal-preserving kappa, log-space Bayes
│   │   ├── cascade.py                   # Continuous & discrete-timetable scheduled propagation
│   │   ├── observations.py              # Signal, Delay, Position (censored survival), Clock events
│   │   ├── fees.py                      # 12306 HSR refund/change, AIR_DEMO_V1, hotel cliff (integer fen)
│   │   ├── losses.py                    # Policy outcome accounting & LossBreakdown
│   │   ├── stopping.py                  # Decision epochs, Bellman backward induction, decision_cliff_at
│   │   └── pareto.py                    # Exact recursive non-dominated frontier
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── repository.py                # PlanRepository protocol & canonical snapshot_id hashing
│   │   ├── memory.py                    # Thread-safe in-memory repository (same CAS/idempotency rules)
│   │   └── sqlite.py                    # SQLite WAL single-transaction BEGIN IMMEDIATE CAS store
│   ├── api/
│   │   ├── __init__.py
│   │   └── router.py                    # 8 backend HTTP routes + unified error envelope handlers
│   └── agent/
│       ├── __init__.py
│       ├── router.py                    # Exports create_agent_router(service) -> APIRouter (/chat, /replan)
│       ├── orchestrator.py              # Deterministic grounded advisor + optional LLM tool-calling adapter
│       ├── grounding.py                 # RFC 6901 JSON Pointer Evidence extractor & numeric verifier
│       ├── tools.py                     # 7-tool registry + JSON Schema Draft 2020-12 builder
│       └── mcp_server.py                # MCP 2025-11-25 stdio JSON-RPC 2.0 server (`main()`)
├── data/
│   └── scenarios.py                     # 4 canonical Golden Demo Cases (immutable builders)
├── benchmarks/
│   └── run_benchmarks.py                # Reproducible seed=20261231 Golden + 400-stress + MC verifier
├── frontend/
│   ├── index.html                       # Zero-build ES6 SPA shell (zero CDN links)
│   ├── styles/
│   │   ├── tokens.css                   # Typography, palette, spacing, dark/light tokens
│   │   └── app.css                      # Responsive control-room layout
│   └── js/
│       ├── app.js                       # Entry point & controller wiring
│       ├── api.js                       # Native fetch JSON client + UTF-8 ReadableStream SSE decoder
│       ├── state.js                     # Immutable client store (scenario/plan, kappa, CAS version)
│       ├── timeline.js                  # Interactive multi-leg itinerary & cutoff/horizon visualizer
│       ├── pmf-chart.js                 # Custom inline SVG arrival PMF + deadline/strand markers
│       ├── cliff-chart.js               # Custom inline SVG fee-cliff & forced-deferral loss curve
│       ├── pareto-chart.js              # Custom inline SVG Expected Loss vs On-Time Prob Pareto scatter
│       └── copilot.js                   # Streaming grounded copilot drawer with clickable Evidence pills
└── tests/
    ├── backend/
    ├── agent/
    └── frontend/
```

---

## 4. Application Lifecycle, Late-Import Hook, CORS & Static Hosting

### 4.1 FastAPI Lifespan & Resource Cleanup (`main.py`)

`create_app(...)` MUST manage resources using FastAPI's async `lifespan` context manager (no deprecated `@app.on_event`):

1. **Startup**:
   - Initialize `ThreadPoolExecutor(max_workers=4, thread_name_prefix="tripguard-engine")` for CPU-bound NumPy PMF/DP/benchmark calls so the asyncio event loop stays responsive.
   - Open the configured repository (`SQLitePlanRepository` when `TRIPGUARD_DB_PATH` is set, defaulting to `data/tripguard.sqlite3` or `:memory:` in tests; enable `PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;`).
   - Run schema migrations idempotently (`CREATE TABLE IF NOT EXISTS ...`).
2. **Shutdown**:
   - Close all SQLite connections cleanly.
   - Shut down the `ThreadPoolExecutor(wait=True, cancel_futures=True)`.

### 4.2 Late-Import `create_agent_router` Hook

To guarantee `tg-backend` and `tg-agent` can develop and test independently without circular imports or broken builds:

```python
try:
    from tripguard.agent.router import create_agent_router
except ModuleNotFoundError as exc:
    if exc.name != "tripguard.agent.router":
        raise
    app.state.agent_available = False
    register_unavailable_agent_routes(app)  # POST /api/agent/chat & /replan -> 503 AGENT_UNAVAILABLE
else:
    app.state.agent_available = True
    app.include_router(create_agent_router(service), prefix="/api/agent")
```

- `create_agent_router(service: TripGuardServiceProtocol) -> APIRouter` defines `/chat` and `/replan` (NO `/api/agent` prefix inside `agent/router.py`).
- Any import error *inside* an existing `tripguard.agent.*` module MUST propagate loudly (never swallowed as `503`).
- `GET /api/health` reflects `agent_available: bool(app.state.agent_available)`.

### 4.3 CORS Default Policy (Localhost-Only)

Configure `CORSMiddleware` with safe localhost defaults (never `allow_origins=["*"]` with credentials):

- Default `allow_origins`:
  - `http://127.0.0.1:8000`
  - `http://localhost:8000`
  - `http://127.0.0.1:8080`
  - `http://localhost:8080`
- Override via comma-separated env var `TRIPGUARD_CORS_ORIGINS` (validated non-wildcard if credentials enabled).
- `allow_methods=["GET", "POST", "OPTIONS"]`, `allow_headers=["Content-Type", "Accept"]`, `allow_credentials=False`.

### 4.4 Zero-Build Vanilla ES6 SPA Hosting

- Node.js / npm are NOT installed on the host and MUST NOT be required.
- `frontend/` uses pure ES2022 modules (`<script type="module" src="/js/app.js"></script>`), native `fetch` + `ReadableStream` + `TextDecoder("utf-8")` for SSE, and custom inline `<svg>` charts.
- **Zero external CDN links** (no Google Fonts CDN, no Chart.js/D3 CDN, no Tailwind CDN) so the entire application runs 100% offline.
- Mount `StaticFiles(directory=frontend_dir, html=True)` **LAST** on `/` so `/api/*` routes always take precedence.

---

## 5. Plan Versioning, Atomic CAS & Event Idempotency

### 5.1 Dual Monotonic Counters

Every persisted plan tracks:
- `revision` (`int >= 0`): incremented by `1` on each accepted persisted `replan`.
- `state_seq` (`int >= 0`): incremented by the count of *newly accepted* live observations.
- `based_on_state_seq` (`int | None`): the `state_seq` at which the last persisted replan was computed. A plan's recommendation is stale iff `based_on_state_seq is not None and based_on_state_seq != state_seq`.

| Operation | `revision` Δ | `state_seq` Δ | Notes |
|---|---:|---:|---|
| Read (`evaluate`, `compare`, `fee_cliff`, `chat`) | `0` | `0` | Never mutates storage |
| Preview (`persist=False` on `disruptions` / `replan`) | `0` | `0` | Never mutates storage |
| Persist $n$ new observations (`disruptions`) | `0` | $+n$ | Idempotent replays contribute `0` |
| Persist replan with $0$ events (`replan`) | $+1$ | `0` | Refreshes `based_on_state_seq = state_seq` |
| Persist replan with $n$ new events (`replan`) | $+1$ | $+n$ | Atomic single transaction |

### 5.2 Atomic SQLite CAS Transaction & `event_id` Idempotency

All persisted writes execute inside a single `BEGIN IMMEDIATE` transaction (and an equivalent single `threading.Lock` in `InMemoryPlanRepository`):

```sql
CREATE TABLE IF NOT EXISTS plans (
    plan_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL CHECK (revision >= 0),
    state_seq INTEGER NOT NULL CHECK (state_seq >= 0),
    based_on_state_seq INTEGER,
    snapshot_id TEXT NOT NULL,
    trip_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plan_events (
    plan_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    payload_sha256 TEXT NOT NULL,
    event_json TEXT NOT NULL,
    PRIMARY KEY (plan_id, event_id),
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id) ON DELETE CASCADE
);
```

Transaction rules:
1. **Create (`expected_revision == 0 and expected_state_seq == 0`)**: Must supply `plan_id` + exactly one of `scenario_id` or `trip`. `INSERT INTO plans ...`; duplicate `plan_id` raises `409 PLAN_CONFLICT`.
2. **Update (`expected_revision > 0 or expected_state_seq > 0`)**: Must supply `plan_id` only (no `scenario_id` or `trip`). Check each incoming `event.id` against `plan_events`:
   - If `(plan_id, event.id)` already exists with identical `payload_sha256`: classify as **idempotent replay** (do not re-apply to trip or increment `state_seq`; record in `replayed_event_ids`).
   - If `(plan_id, event.id)` already exists with a **different** `payload_sha256`: rollback and return `409 DUPLICATE_EVENT`.
   - If all incoming events are pure idempotent replays and no new replan revision is requested (`disruptions` retry), return `200 OK` with current snapshot and `accepted_event_ids = ()`.
   - Otherwise execute `UPDATE plans SET revision = revision + :rev_delta, state_seq = state_seq + :new_events, ... WHERE plan_id = :plan_id AND revision = :expected_revision AND state_seq = :expected_state_seq`. Require `rowcount == 1`; if `0`, rollback and return `409 PLAN_CONFLICT` with actual `(actual_revision, actual_state_seq)` in `details`.
3. **Cross-process consistency**: When both FastAPI and `tripguard-mcp` need shared plan state, configure both with the same `TRIPGUARD_DB_PATH` SQLite file (WAL mode).

---

## 6. Runtime Configuration Defaults

| Parameter | Locked Default | Env Override |
|---|---|---|
| Numerical precision | `numpy.float64` (expected loss), integer fen (monetary rules) | — |
| Time grid step | `1` minute (`origin_at` to `horizon_at`) | — |
| Default Golden Case horizon | `720` minutes (max `43,200` minutes) | — |
| Latent severity regimes | `5` (`calm`, `mild`, `moderate`, `severe`, `extreme`) | — |
| Benchmark RNG seed | `20261231` (`np.random.default_rng(20261231)`) | — |
| Monte Carlo validation samples | `20,000` per evaluated combination | — |
| Probability conservation tolerance | `1e-12` | — |
| Decision tie-break tolerance | `1e-9` CNY | — |
| Default display timezone | `Asia/Shanghai` (wire timestamps always UTC RFC 3339) | — |
| SQLite database path | `data/tripguard.sqlite3` | `TRIPGUARD_DB_PATH` |
| CORS allowed origins | `http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:8080,http://localhost:8080` | `TRIPGUARD_CORS_ORIGINS` |
| MCP protocol version | `2025-11-25` (stdio, `tripguard-mcp`) | — |
