"""TripGuard Frontend Smoke, Contract Alignment, Phase 3 Regression & Static Serving Tests."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"
JS_DIR = FRONTEND_DIR / "js"
STYLES_DIR = FRONTEND_DIR / "styles"

EXPECTED_FRONTEND_FILES = (
    "index.html",
    "styles/tokens.css",
    "styles/app.css",
    "js/app.js",
    "js/api.js",
    "js/state.js",
    "js/timeline.js",
    "js/pmf-chart.js",
    "js/cliff-chart.js",
    "js/pareto-chart.js",
    "js/copilot.js",
)

LOCKED_HTTP_ROUTES = (
    "/api/health",
    "/api/scenarios",
    "/api/scenarios/",
    "/api/itinerary/evaluate",
    "/api/itinerary/compare",
    "/api/itinerary/fee-cliff",
    "/api/disruptions",
    "/api/benchmarks/summary",
    "/api/agent/chat",
    "/api/agent/replan",
)

LOCKED_SCENARIO_IDS = (
    "case_a_fee_cliff_window",
    "case_b_correlated_hub_flip",
    "case_c_feeder_rescue",
    "case_d_stranding_min_loss",
)

LOCKED_RECOMMENDATIONS = (
    "HOLD",
    "HOLD_UNTIL_CLIFF",
    "REBOOK_NOW",
    "SWITCH_FEEDER",
    "CANCEL_DOWNSTREAM",
    "ABORT_MIN_LOSS",
)

LOCKED_BREAKDOWN_FIELDS = (
    "fee_cny",
    "fare_delta_cny",
    "feeder_cny",
    "fallback_cny",
    "meeting_cny",
    "overnight_cny",
    "hotel_cny",
    "wasted_ticket_cny",
    "replacement_cny",
)


def _all_frontend_assets() -> list[Path]:
    return sorted(
        p for p in FRONTEND_DIR.rglob("*") if p.is_file() and p.suffix in {".html", ".css", ".js"}
    )


def _strip_js_comments(source: str) -> str:
    without_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", without_block)


def _extract_exports(source: str) -> set[str]:
    clean = _strip_js_comments(source)
    exported: set[str] = set()
    for match in re.finditer(
        r"\bexport\s+(?:async\s+)?(?:function|class|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
        clean,
    ):
        exported.add(match.group(1))
    for match in re.finditer(r"\bexport\s*\{([^}]+)\}", clean):
        for part in match.group(1).split(","):
            item = part.strip()
            if not item:
                continue
            alias = item.split(" as ")[-1].strip()
            exported.add(alias)
    return exported


def test_required_frontend_files_exist() -> None:
    for rel in EXPECTED_FRONTEND_FILES:
        path = FRONTEND_DIR / rel
        assert path.is_file(), f"Missing required frontend file: {rel}"
        assert path.stat().st_size > 0, f"Empty frontend file: {rel}"


def test_zero_external_cdn_or_remote_urls() -> None:
    url_pattern = re.compile(r"https?://|//cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr", re.I)
    for asset in _all_frontend_assets():
        content = asset.read_text(encoding="utf-8")
        match = url_pattern.search(content)
        assert match is None, f"Forbidden remote/CDN reference in {asset.name}: {match.group(0)}"


def test_html_local_asset_references_resolve() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:href|src)="(/[^"]+)"', html)
    assert "/styles/tokens.css" in refs
    assert "/styles/app.css" in refs
    assert "/js/app.js" in refs
    for ref in refs:
        target = FRONTEND_DIR / ref.lstrip("/")
        assert target.is_file(), f"index.html references missing local asset: {ref}"


def test_es6_imports_resolve_exported_and_used() -> None:
    import_re = re.compile(
        r"import\s*\{([^}]+)\}\s*from\s*[\"'](\./[^\"']+)[\"']\s*;",
        flags=re.DOTALL,
    )
    js_files = sorted(JS_DIR.glob("*.js"))
    assert len(js_files) == 8

    exports_by_file = {
        js_file.name: _extract_exports(js_file.read_text(encoding="utf-8"))
        for js_file in js_files
    }

    for js_file in js_files:
        raw = js_file.read_text(encoding="utf-8")
        clean = _strip_js_comments(raw)
        body_without_imports = import_re.sub("", clean)

        for match in import_re.finditer(clean):
            symbols_blob, rel_path = match.group(1), match.group(2)
            target = (js_file.parent / rel_path).resolve()
            assert target.is_file(), f"{js_file.name} imports missing module {rel_path}"

            target_exports = exports_by_file[target.name]
            for raw_sym in symbols_blob.split(","):
                sym = raw_sym.strip()
                if not sym:
                    continue
                if " as " in sym:
                    orig, local = (p.strip() for p in sym.split(" as ", 1))
                else:
                    orig = local = sym
                assert orig in target_exports, (
                    f"{js_file.name} imports '{orig}' from {target.name}, "
                    f"which is not exported ({sorted(target_exports)})"
                )
                assert re.search(rf"\b{re.escape(local)}\b", body_without_imports), (
                    f"Unused import '{local}' in {js_file.name}"
                )


def test_all_dom_ids_queried_in_app_exist_in_index_html() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    app_js = (JS_DIR / "app.js").read_text(encoding="utf-8")
    runtime_ids = {"dismissBannerBtn", "syncConflictBtn"}
    queried_ids = set(re.findall(r'\$\("([^"]+)"\)', app_js)) - runtime_ids
    missing = sorted(queried_ids - html_ids)
    assert not missing, f"app.js queries DOM IDs missing from index.html: {missing}"


def test_api_routes_strictly_aligned_to_contract() -> None:
    api_js = (JS_DIR / "api.js").read_text(encoding="utf-8")
    for route in LOCKED_HTTP_ROUTES:
        assert route in api_js, f"Missing locked API route in api.js: {route}"

    allowed_prefixes = (
        "/api/health",
        "/api/scenarios",
        "/api/itinerary/evaluate",
        "/api/itinerary/compare",
        "/api/itinerary/fee-cliff",
        "/api/disruptions",
        "/api/benchmarks/summary",
        "/api/agent/chat",
        "/api/agent/replan",
    )
    for js_file in sorted(JS_DIR.glob("*.js")):
        text = js_file.read_text(encoding="utf-8")
        for found in re.findall(r'["`](/api/[a-zA-Z0-9_/\-${}()]+)["`]', text):
            assert any(found.startswith(prefix) for prefix in allowed_prefixes), (
                f"Uncontracted API route '{found}' in {js_file.name}"
            )


def test_contract_dto_keys_and_api_02_sse_decoder_present() -> None:
    state_js = (JS_DIR / "state.js").read_text(encoding="utf-8")
    api_js = (JS_DIR / "api.js").read_text(encoding="utf-8")
    copilot_js = (JS_DIR / "copilot.js").read_text(encoding="utf-8")
    cliff_js = (JS_DIR / "cliff-chart.js").read_text(encoding="utf-8")
    index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")

    for sid in LOCKED_SCENARIO_IDS:
        assert sid in state_js, f"Missing scenario_id {sid}"
    for rec in LOCKED_RECOMMENDATIONS:
        assert rec in state_js, f"Missing recommendation {rec}"
    for field in LOCKED_BREAKDOWN_FIELDS:
        assert field in state_js, f"Missing LossBreakdown field {field}"

    for cas_key in ("expected_revision", "expected_state_seq", "plan_id", "snapshot_id"):
        assert cas_key in state_js, f"Missing CAS key {cas_key}"
    assert "??" in state_js

    # API-02: UTF-8 ReadableStream SSE decoder + all 6 SSE event kinds + strict truncation/monotonicity
    assert 'TextDecoder("utf-8")' in api_js
    assert "{ stream: true }" in api_js
    assert "STREAM_TRUNCATED" in api_js
    assert "SSE_PROTOCOL_ERROR" in api_js
    assert "numericId <= lastNumericId" in api_js
    for sse_event in ('"meta"', '"tool_start"', '"tool_result"', '"delta"', '"done"', '"error"'):
        assert sse_event in api_js, f"Missing SSE event handler {sse_event}"

    # RFC 6901 pointer escaping & Evidence pills
    assert "~1" in state_js and "~0" in state_js
    assert "evidence-pill" in copilot_js
    assert "snapshot_id" in copilot_js

    # Benchmark synthetic badge & cliff anti-clipping
    assert "synthetic_ground_truth" in index_html
    assert "Math.min(width - padRight - pillW" in cliff_js


def test_phase3_p1_13_to_16_and_p2_26_regression_guards() -> None:
    """Verify every Phase 3 audit fix (P1-13..P1-16, P2-26, #56 P2-2..P2-4) is enforced."""
    state_js = (JS_DIR / "state.js").read_text(encoding="utf-8")
    app_js = (JS_DIR / "app.js").read_text(encoding="utf-8")
    copilot_js = (JS_DIR / "copilot.js").read_text(encoding="utf-8")
    timeline_js = (JS_DIR / "timeline.js").read_text(encoding="utf-8")
    pmf_js = (JS_DIR / "pmf-chart.js").read_text(encoding="utf-8")
    cliff_js = (JS_DIR / "cliff-chart.js").read_text(encoding="utf-8")
    pareto_js = (JS_DIR / "pareto-chart.js").read_text(encoding="utf-8")

    # P1-13: Selection generation / context guard across chat, disruption, replan, scenario switch
    assert "bumpSelectionGen" in state_js
    assert "getSelectionGen" in state_js
    assert "cancelActiveRequest" in copilot_js and "cancelActiveRequest()" in app_js
    assert "isStillCurrent()" in copilot_js
    assert "store.getSelectionGen() !== opGen" in app_js
    assert "capturedContext.selectionGen" in app_js

    # P1-14 + #56 P2-2/P2-3: Active preview draft + separate persisted CAS + kappa sync
    assert "draftPreviewActive" in state_js and "draftPreviewActive" in app_js
    assert "persistedVersion" in state_js and "persistedVersion" in app_js
    assert "isKappaModifiedFromTrip" in state_js
    assert "effectiveKappa = toNum(res.trip?.kappa)" in app_js

    # P1-15 + #56 P2-4: Strict (tool, snapshot_id) doc cache, RFC 6901 leading-zero regex, kappa scalar, panic target
    assert "RFC6901_ARRAY_INDEX_RE = /^(0|[1-9]\\d*)$/" in state_js
    assert "registerSnapshotDoc" in state_js and "lookupSnapshotDoc" in state_js
    assert "verifyEvidenceAgainstSnapshot" in copilot_js
    assert "evidenceValuesMatch" in state_js and "evidenceValuesMatch" in copilot_js
    assert 'ev.pointer.endsWith("/kappa")' in copilot_js
    assert 'pointer.startsWith("/policy/savings_")' in copilot_js

    # P1-16: Effective itinerary timeline + pre-binned PMF deadline split + separate stranded & abort bars
    assert "resolveEffectiveItinerary" in timeline_js
    assert "effective.aborted" in timeline_js
    assert "classifyAndBinPmf" in pmf_js
    assert "meetMin + 1" in pmf_js
    assert 'data-category="stranded"' in pmf_js and 'data-category="abort"' in pmf_js

    # P2-26: Signed monetary curves with gaps in cliff chart + signed negative Pareto domain
    assert "buildStepPathWithGaps" in cliff_js
    assert "feeNum + fareDeltaNum" in cliff_js
    assert 'data-series="hotel-fee"' in cliff_js and 'data-series="ticket-tx"' in cliff_js
    assert "Math.floor((rawMin - pad) / 50) * 50" in pareto_js
    assert "Math.max(0, Math.floor((Math.min(" not in pareto_js


def test_fastapi_static_serving_smoke() -> None:
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    staticfiles = pytest.importorskip("fastapi.staticfiles")

    app = fastapi.FastAPI()
    app.mount("/", staticfiles.StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    with testclient.TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers["content-type"]
        assert "TripGuard" in root.text

        css = client.get("/styles/tokens.css")
        assert css.status_code == 200
        assert "text/css" in css.headers["content-type"]

        for js_name in (
            "app.js",
            "api.js",
            "state.js",
            "timeline.js",
            "pmf-chart.js",
            "cliff-chart.js",
            "pareto-chart.js",
            "copilot.js",
        ):
            resp = client.get(f"/js/{js_name}")
            assert resp.status_code == 200, f"StaticFiles failed to serve /js/{js_name}"
            assert "javascript" in resp.headers["content-type"]
