"""RFC 6901 JSON Pointer Evidence extractor, typed claim validator, and strict D6 verifier."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tripguard.contracts import CompareResponse, Evidence, Recommendation

_CANONICAL_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})\b")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_CLOCK_RE = re.compile(r"\b(?:[01]\d|2[0-3]):[0-5]\d\b")
_ID_TOKEN_RE = re.compile(
    r"\b(?:snap_[A-Za-z0-9_-]+|ev_[A-Za-z0-9_-]+|case_[a-z0-9_]+|"
    r"plan_[A-Za-z0-9_-]+|[A-Za-z]+_[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*|"
    r"G\d{1,4}|D\d{1,4}|K\d{1,4}|CA\d{3,4}|MU\d{3,4}|CZ\d{3,4}|12306)\b"
)
_PERCENT_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|pp\b|个百分点)")
_CNY_PREFIX_RE = re.compile(r"(?:¥|￥|CNY\s*)([+-]?\d+(?:,\d{3})*(?:\.\d+)?)")
_CNY_SUFFIX_RE = re.compile(r"([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:元|CNY\b)")
_PLAIN_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z0-9_])")

_ALL_RECOMMENDATIONS: tuple[Recommendation, ...] = (
    "HOLD",
    "HOLD_UNTIL_CLIFF",
    "REBOOK_NOW",
    "SWITCH_FEEDER",
    "CANCEL_DOWNSTREAM",
    "ABORT_MIN_LOSS",
)

# Reject affirmative commercial transaction confirmations (CN + EN).
_COMMERCIAL_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<!未)(?<!没有)(?<!不会)(?<!并未)"
        r"已为您(?:完成|成功)?(?:购票|出票|订票|改签|退票|取消酒店)"
    ),
    re.compile(
        r"(?<!未)(?<!没有)(?<!不会)(?<!并未)"
        r"已经(?:完成|成功)?(?:购票|出票|订票|改签|退票|取消酒店)"
    ),
    re.compile(
        r"(?<!未)(?<!没有)(?<!不会)(?<!并未)"
        r"(?:退票|改签|购票|订票|出票|取消酒店)(?:已|已经)?(?:完成|成功)"
    ),
    re.compile(r"(?<!未)(?<!没有)(?<!不会)(?<!并未)退款已(?:到账|退回|完成)"),
    re.compile(
        r"(?<!not\s)(?<!never\s)\b(?:have|has)\s+"
        r"(?:booked|purchased|rebooked|cancelled|canceled|refunded)\s+your\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!not\s)(?<!never\s)\b(?:ticket|hotel|booking|reservation)\s+"
        r"(?:has\s+been|was|is)\s+"
        r"(?:booked|purchased|rebooked|cancelled|canceled|refunded)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!not\s)(?<!never\s)\b(?:refunded|booked|rebooked|cancelled|canceled)"
        r"\s+successfully\b",
        re.IGNORECASE,
    ),
)

_ABORT_MENTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:主动放弃|放弃行程|止损放弃|ABORT_MIN_LOSS|\babort\b|\babandon(?:ing|ment)?\b)",
        re.IGNORECASE,
    ),
)

_ABORT_DISTINCTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:并非|不是|不代表|区别于|不同于).{0,18}(?:成功到达|准点到达|正常抵达|顺利到达)"),
    re.compile(
        r"(?:not|distinct\s+from|rather\s+than).{0,24}"
        r"(?:successful\s+arrival|on-time\s+arrival|arriving)",
        re.IGNORECASE,
    ),
)

_RECOMMENDATION_DIRECTIVES: dict[Recommendation, tuple[str, ...]] = {
    "HOLD_UNTIL_CLIFF": (
        "建议观望至费率悬崖",
        "先观望至悬崖",
        "recommend holding until the cliff",
        "wait until the fee cliff",
    ),
    "HOLD": (
        "建议维持原方案",
        "继续持有原票",
        "recommend holding your current",
        "keep holding forever",
        "stay on the metro",
        "do not take a taxi",
    ),
    "REBOOK_NOW": (
        "建议立即改签",
        "建议立刻改签",
        "recommend rebooking now",
        "rebook immediately",
    ),
    "SWITCH_FEEDER": (
        "建议立即切换接驳",
        "建议改乘网约车",
        "recommend switching feeder",
        "switch to taxi now",
    ),
    "CANCEL_DOWNSTREAM": (
        "建议先取消下游酒店",
        "recommend cancelling the hotel now",
        "recommend canceling the hotel now",
    ),
    "ABORT_MIN_LOSS": (
        "建议主动放弃行程止损",
        "建议立即止损放弃",
        "recommend aborting the trip",
        "recommend abandoning the trip",
    ),
}

ClaimFormat = Literal["cny", "pct", "utc", "scalar"]


class TypedClaimSelection(BaseModel):
    """Single typed grounded claim selected by an online model for deterministic rendering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: str = Field(..., min_length=1, max_length=64)
    metric: str = Field(..., min_length=1, max_length=64)
    pointer: str = Field(..., min_length=1, max_length=256)
    format: ClaimFormat
    display_value: str | None = Field(default=None, max_length=64)


class OnlineClaimPlan(BaseModel):
    """Strict structured output contract for online LLM narrative selection (P0-02)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    recommendation: Recommendation
    claims: tuple[TypedClaimSelection, ...] = Field(..., min_length=1, max_length=12)


@dataclass(frozen=True)
class GroundingReport:
    """Result of verifying text and Evidence items against Invariant D6."""

    ok: bool
    reasons: tuple[str, ...]


def format_canonical_cny(value: float) -> str:
    """Canonical 2-decimal CNY display string."""
    return f"¥{round(value, 2):,.2f}"


def format_canonical_pct(prob: float) -> str:
    """Canonical 2-decimal percentage display string."""
    return f"{round(prob * 100.0, 2):.2f}%"


def format_canonical_scalar(value: float) -> str:
    """Canonical exact scalar string (preserving e.g. 0.555 without rounding drift)."""
    rounded = round(value, 6)
    if rounded == int(rounded):
        return f"{rounded:.2f}"
    text = f"{rounded:.6f}".rstrip("0")
    if len(text.split(".")[1]) == 1:
        text += "0"
    return text


def escape_pointer_token(token: str) -> str:
    """Escape a single path segment according to RFC 6901."""
    return token.replace("~", "~0").replace("/", "~1")


def build_pointer(*parts: str | int) -> str:
    """Build an RFC 6901 JSON Pointer from path segments."""
    if not parts:
        return ""
    return "/" + "/".join(escape_pointer_token(str(part)) for part in parts)


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 JSON Pointer against a JSON-like Python structure."""
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid RFC 6901 JSON Pointer: {pointer!r}")

    current: Any = document
    for raw_token in pointer[1:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if token not in current:
                raise KeyError(f"Key {token!r} not found while resolving {pointer!r}")
            current = current[token]
        elif isinstance(current, (list, tuple)):
            if not _CANONICAL_INDEX_RE.match(token):
                raise IndexError(f"Invalid array index {token!r} in {pointer!r}")
            idx = int(token)
            if idx >= len(current):
                raise IndexError(f"Index {idx} out of range while resolving {pointer!r}")
            current = current[idx]
        else:
            raise TypeError(
                f"Cannot traverse into {type(current).__name__} at token {token!r} ({pointer!r})"
            )
    return current


def _coerce_evidence_value(raw: Any) -> str | bool | float:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        return raw
    raise TypeError(f"Unsupported Evidence value type: {type(raw).__name__}")


def make_evidence(
    ev_id: str,
    snapshot_id: str,
    tool: str,
    payload: dict[str, Any],
    pointer: str,
    unit: str,
) -> Evidence:
    """Construct an Evidence DTO directly from a verified RFC 6901 pointer."""
    resolved = resolve_pointer(payload, pointer)
    value = _coerce_evidence_value(resolved)
    return Evidence(
        id=ev_id,
        snapshot_id=snapshot_id,
        tool=tool,
        pointer=pointer,
        value=value,
        unit=unit,  # type: ignore[arg-type]
    )


def format_local_time(utc_iso: str, timezone_name: str) -> str:
    """Format a UTC ISO-8601 timestamp into local HH:MM using ZoneInfo."""
    normalized = utc_iso[:-1] + "+00:00" if utc_iso.endswith("Z") else utc_iso
    dt = datetime.fromisoformat(normalized)
    local_dt = dt.astimezone(ZoneInfo(timezone_name))
    return local_dt.strftime("%H:%M")


def format_local_date_time(utc_iso: str, timezone_name: str) -> str:
    """Format a UTC ISO-8601 timestamp into local YYYY-MM-DD HH:MM."""
    normalized = utc_iso[:-1] + "+00:00" if utc_iso.endswith("Z") else utc_iso
    dt = datetime.fromisoformat(normalized)
    local_dt = dt.astimezone(ZoneInfo(timezone_name))
    return local_dt.strftime("%Y-%m-%d %H:%M")


def extract_compare_evidence(
    payload: dict[str, Any],
    snapshot_id: str,
    *,
    tool: str = "compare_strategies",
    pointer_prefix: str = "",
) -> tuple[Evidence, ...]:
    """Extract comprehensive RFC 6901 Evidence entries from a CompareResponse payload."""
    items: list[Evidence] = []

    def add(ev_id: str, rel_pointer: str, unit: str) -> None:
        full_ptr = f"{pointer_prefix}{rel_pointer}"
        val = resolve_pointer(payload, full_ptr)
        if val is None:
            return
        items.append(make_evidence(ev_id, snapshot_id, tool, payload, full_ptr, unit))

    add("ev_rec", "/policy/recommendation", "text")
    add("ev_act", "/policy/action", "text")
    add("ev_cliff_at", "/policy/decision_cliff_at", "UTC")
    add("ev_now", "/now", "UTC")
    add("ev_tz", "/timezone", "text")

    add("ev_opt_loss", "/policy/metrics/expected_loss_cny", "CNY")
    add("ev_opt_cash", "/policy/metrics/expected_cash_loss_cny", "CNY")
    add("ev_opt_on_time", "/policy/metrics/on_time_prob", "probability")
    add("ev_opt_late", "/policy/metrics/late_prob", "probability")
    add("ev_opt_strand", "/policy/metrics/strand_prob", "probability")
    add("ev_opt_abort", "/policy/metrics/abort_prob", "probability")
    add("ev_opt_overflow", "/policy/metrics/horizon_overflow_prob", "probability")
    add("ev_save_hold", "/policy/savings_vs_hold_cny", "CNY")
    add("ev_save_panic", "/policy/savings_vs_panic_cny", "CNY")

    # /posterior/kappa is a dimensionless coupling scalar (e.g. 0.94), not a percentage.
    add("ev_kappa", "/posterior/kappa", "text")
    posterior = resolve_pointer(payload, f"{pointer_prefix}/posterior/posterior")
    for idx in range(len(posterior)):
        add(f"ev_post_{idx}", f"/posterior/posterior/{idx}", "probability")

    strategies = resolve_pointer(payload, f"{pointer_prefix}/strategies")
    for idx, strat in enumerate(strategies):
        code = str(strat["strategy"]).lower()
        add(f"ev_s_{code}_loss", f"/strategies/{idx}/metrics/expected_loss_cny", "CNY")
        add(f"ev_s_{code}_cash", f"/strategies/{idx}/metrics/expected_cash_loss_cny", "CNY")
        add(f"ev_s_{code}_on", f"/strategies/{idx}/metrics/on_time_prob", "probability")
        add(f"ev_s_{code}_strand", f"/strategies/{idx}/metrics/strand_prob", "probability")
        add(f"ev_s_{code}_abort", f"/strategies/{idx}/metrics/abort_prob", "probability")
        breakdown = strat.get("breakdown", {})
        for field_name in (
            "fee_cny",
            "fare_delta_cny",
            "feeder_cny",
            "fallback_cny",
            "meeting_cny",
            "overnight_cny",
            "hotel_cny",
            "wasted_ticket_cny",
            "replacement_cny",
        ):
            if field_name in breakdown and float(breakdown[field_name]) != 0.0:
                short = field_name.removesuffix("_cny")
                add(
                    f"ev_b_{code}_{short}",
                    f"/strategies/{idx}/breakdown/{field_name}",
                    "CNY",
                )

    return tuple(items)


def extract_fee_cliff_evidence(
    payload: dict[str, Any],
    snapshot_id: str,
    *,
    tool: str = "fee_cliff",
    pointer_prefix: str = "",
) -> tuple[Evidence, ...]:
    """Extract RFC 6901 Evidence entries for key cliff points in a FeeCliffResponse payload."""
    items: list[Evidence] = []
    curve = resolve_pointer(payload, f"{pointer_prefix}/curve")
    cliff_at = resolve_pointer(payload, f"{pointer_prefix}/policy/decision_cliff_at")

    chosen_indices: list[int] = []
    if curve:
        chosen_indices.append(0)
        for idx, pt in enumerate(curve):
            if cliff_at is not None and pt.get("at") == cliff_at:
                chosen_indices.append(idx)
                if idx + 1 < len(curve):
                    chosen_indices.append(idx + 1)
        prev_hotel = curve[0].get("hotel_cancel_fee_cny")
        prev_fee = curve[0].get("fee_cny")
        for idx, pt in enumerate(curve[1:], start=1):
            if pt.get("hotel_cancel_fee_cny") != prev_hotel:
                chosen_indices.extend([idx - 1, idx])
                prev_hotel = pt.get("hotel_cancel_fee_cny")
            if pt.get("fee_cny") != prev_fee:
                chosen_indices.extend([idx - 1, idx])
                prev_fee = pt.get("fee_cny")

    seen: set[int] = set()
    for idx in chosen_indices:
        if idx in seen or idx < 0 or idx >= len(curve):
            continue
        seen.add(idx)
        base = f"{pointer_prefix}/curve/{idx}"
        pt = curve[idx]
        items.append(
            make_evidence(f"ev_fc_{idx}_at", snapshot_id, tool, payload, f"{base}/at", "UTC")
        )
        items.append(
            make_evidence(
                f"ev_fc_{idx}_loss",
                snapshot_id,
                tool,
                payload,
                f"{base}/optimal/expected_loss_cny",
                "CNY",
            )
        )
        items.append(
            make_evidence(
                f"ev_fc_{idx}_hotel",
                snapshot_id,
                tool,
                payload,
                f"{base}/hotel_cancel_fee_cny",
                "CNY",
            )
        )
        if pt.get("fee_cny") is not None:
            items.append(
                make_evidence(
                    f"ev_fc_{idx}_fee",
                    snapshot_id,
                    tool,
                    payload,
                    f"{base}/fee_cny",
                    "CNY",
                )
            )
        if pt.get("fare_delta_cny") is not None:
            items.append(
                make_evidence(
                    f"ev_fc_{idx}_delta",
                    snapshot_id,
                    tool,
                    payload,
                    f"{base}/fare_delta_cny",
                    "CNY",
                )
            )

    return tuple(items)


def _describe_pointer_ownership(
    pointer: str,
    comparison: CompareResponse,
) -> tuple[str, str] | None:
    """Return canonical (strategy_or_scope, metric_name) owned by an Evidence pointer."""
    parts = pointer.lstrip("/").split("/")
    if not parts:
        return None
    if parts[0] == "policy":
        if len(parts) == 3 and parts[1] == "metrics":
            return ("POLICY", parts[2])
        if len(parts) == 2:
            return ("POLICY", parts[1])
        return None
    if parts[0] == "posterior":
        if len(parts) == 2 and parts[1] == "kappa":
            return ("POSTERIOR", "kappa")
        if len(parts) == 3 and parts[1] == "posterior" and parts[2].isdigit():
            idx = int(parts[2])
            if 0 <= idx < len(comparison.posterior.regimes):
                return ("POSTERIOR", comparison.posterior.regimes[idx])
        return None
    if parts[0] == "strategies" and len(parts) == 4 and parts[1].isdigit():
        idx = int(parts[1])
        if 0 <= idx < len(comparison.strategies) and parts[2] in ("metrics", "breakdown"):
            return (comparison.strategies[idx].strategy, parts[3])
        return None
    if parts[0] == "curve" and len(parts) >= 3 and parts[1].isdigit():
        return ("FEE_CLIFF", parts[-1])
    return None


def _expected_format_for_evidence(ev: Evidence) -> ClaimFormat | None:
    if ev.unit == "CNY":
        return "cny"
    if ev.unit == "probability":
        return "pct"
    if ev.unit == "UTC":
        return "utc"
    if ev.unit == "text" and isinstance(ev.value, float) and not isinstance(ev.value, bool):
        return "scalar"
    return None


def format_evidence_claim(ev: Evidence, fmt: ClaimFormat, timezone_name: str) -> str:
    """Render one validated Evidence value using exact canonical formatting."""
    if fmt == "cny":
        return format_canonical_cny(float(ev.value))
    if fmt == "pct":
        return format_canonical_pct(float(ev.value))
    if fmt == "utc":
        utc_iso = str(ev.value)
        return f"{format_local_time(utc_iso, timezone_name)}（UTC {utc_iso}）"
    return format_canonical_scalar(float(ev.value))


def parse_and_validate_online_claim_plan(
    raw_content: str,
    evidence: tuple[Evidence, ...],
    comparison: CompareResponse,
) -> tuple[
    OnlineClaimPlan | None,
    tuple[tuple[TypedClaimSelection, Evidence], ...],
    tuple[str, ...],
]:
    """Parse and strictly validate an online LLM JSON claim selection plan (P0-02)."""
    text = raw_content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()

    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return None, (), ("Online output is not a typed JSON claim selection.",)

    try:
        plan = OnlineClaimPlan.model_validate(decoded)
    except ValidationError as exc:
        return None, (), (f"Online claim plan schema invalid: {exc.error_count()} errors.",)

    if plan.recommendation != comparison.policy.recommendation:
        return (
            None,
            (),
            (
                f"Online recommendation {plan.recommendation} != "
                f"engine {comparison.policy.recommendation}.",
            ),
        )

    ev_by_pointer = {ev.pointer: ev for ev in evidence}
    resolved_pairs: list[tuple[TypedClaimSelection, Evidence]] = []
    reasons: list[str] = []

    for claim in plan.claims:
        ev = ev_by_pointer.get(claim.pointer)
        if ev is None:
            reasons.append(f"Pointer {claim.pointer!r} not in bound snapshot evidence.")
            continue

        ownership = _describe_pointer_ownership(claim.pointer, comparison)
        if ownership is None:
            reasons.append(f"Unsupported claim pointer {claim.pointer!r}.")
            continue
        owner_strategy, owner_metric = ownership
        if claim.strategy.upper() != owner_strategy.upper():
            reasons.append(
                f"Misattributed strategy {claim.strategy!r} for pointer {claim.pointer!r} "
                f"(actual {owner_strategy!r})."
            )
            continue
        if claim.metric != owner_metric:
            reasons.append(
                f"Misattributed metric {claim.metric!r} for pointer {claim.pointer!r} "
                f"(actual {owner_metric!r})."
            )
            continue

        expected_fmt = _expected_format_for_evidence(ev)
        if expected_fmt is None or claim.format != expected_fmt:
            reasons.append(
                f"Invalid format {claim.format!r} for pointer {claim.pointer!r} "
                f"(expected {expected_fmt!r})."
            )
            continue

        if claim.display_value is not None:
            canonical = _canonical_display_for_check(ev, claim.format, comparison.timezone)
            if claim.display_value.strip() != canonical:
                reasons.append(
                    f"Display rounding drift on {claim.pointer!r}: "
                    f"{claim.display_value!r} != {canonical!r}."
                )
                continue

        resolved_pairs.append((claim, ev))

    if reasons or not resolved_pairs:
        return None, (), tuple(reasons or ("No valid typed claims selected.",))
    return plan, tuple(resolved_pairs), ()


def _canonical_display_for_check(ev: Evidence, fmt: ClaimFormat, timezone_name: str) -> str:
    if fmt == "cny":
        return format_canonical_cny(float(ev.value))
    if fmt == "pct":
        return format_canonical_pct(float(ev.value))
    if fmt == "utc":
        return format_local_time(str(ev.value), timezone_name)
    return format_canonical_scalar(float(ev.value))


def verify_evidence_pointers(
    evidence: tuple[Evidence, ...],
    tool_payloads: dict[tuple[str, str], dict[str, Any]],
    expected_snapshot_id: str,
) -> GroundingReport:
    """Verify every Evidence pointer resolves cleanly to the bound snapshot_id."""
    reasons: list[str] = []
    if not evidence:
        return GroundingReport(ok=False, reasons=("No evidence items attached.",))

    for ev in evidence:
        if ev.snapshot_id != expected_snapshot_id:
            reasons.append(
                f"Evidence {ev.id} snapshot_id {ev.snapshot_id!r} != {expected_snapshot_id!r}"
            )
            continue
        payload = tool_payloads.get((ev.tool, ev.snapshot_id))
        if payload is None:
            reasons.append(f"Missing tool payload for ({ev.tool!r}, {ev.snapshot_id!r})")
            continue
        try:
            resolved = resolve_pointer(payload, ev.pointer)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            reasons.append(f"Unresolvable pointer {ev.pointer!r} for {ev.id}: {exc}")
            continue

        if isinstance(ev.value, bool):
            if resolved is not ev.value:
                reasons.append(f"Boolean mismatch at {ev.pointer}: {resolved!r} != {ev.value!r}")
        elif isinstance(ev.value, float):
            if isinstance(resolved, bool) or not isinstance(resolved, (int, float)):
                reasons.append(f"Numeric mismatch at {ev.pointer}: {resolved!r} != {ev.value!r}")
            elif abs(float(resolved) - ev.value) > 1e-9:
                reasons.append(f"Float value drift at {ev.pointer}: {resolved} != {ev.value}")
        elif resolved != ev.value:
            reasons.append(f"Value mismatch at {ev.pointer}: {resolved!r} != {ev.value!r}")

    return GroundingReport(ok=len(reasons) == 0, reasons=tuple(reasons))


def _parse_float(raw: str) -> float:
    return float(raw.replace(",", ""))


def _collect_authorized_sets(
    evidence: tuple[Evidence, ...],
    timezone_name: str | None,
) -> tuple[list[float], list[float], list[float], set[str], set[str], set[str]]:
    """Collect authorized CNY, probability, scalar floats, UTC ISO strings, dates, and clocks."""
    cny_values: list[float] = []
    prob_values: list[float] = []
    scalar_values: list[float] = []
    iso_values: set[str] = set()
    date_values: set[str] = set()
    clock_values: set[str] = set()

    tz_obj = ZoneInfo(timezone_name) if timezone_name else None

    for ev in evidence:
        if ev.unit == "CNY":
            try:
                num = float(ev.value)
            except (TypeError, ValueError):
                continue
            cny_values.append(num)
            cny_values.append(abs(num))
        elif ev.unit == "probability":
            try:
                num = float(ev.value)
            except (TypeError, ValueError):
                continue
            prob_values.append(num)
        elif ev.unit == "text" and isinstance(ev.value, float) and not isinstance(ev.value, bool):
            scalar_values.append(ev.value)
        elif ev.unit == "UTC" and isinstance(ev.value, str):
            iso_values.add(ev.value)
            normalized = ev.value[:-1] + "+00:00" if ev.value.endswith("Z") else ev.value
            try:
                dt = datetime.fromisoformat(normalized)
            except ValueError:
                continue
            iso_values.add(dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
            iso_values.add(dt.isoformat())
            date_values.add(dt.strftime("%Y-%m-%d"))
            clock_values.add(dt.strftime("%H:%M"))
            if tz_obj is not None:
                local_dt = dt.astimezone(tz_obj)
                date_values.add(local_dt.strftime("%Y-%m-%d"))
                clock_values.add(local_dt.strftime("%H:%M"))

    return cny_values, prob_values, scalar_values, iso_values, date_values, clock_values


def _matches_cny_exact(val: float, authorized: list[float]) -> bool:
    """Require exact canonical 2-decimal display agreement (rejects e.g. ¥65.01 vs ¥65.00)."""
    return any(abs(val - round(ref, 2)) <= 1e-9 or abs(val - ref) <= 1e-9 for ref in authorized)


def _matches_prob_pct_exact(pct_val: float, authorized_probs: list[float]) -> bool:
    """Require exact canonical 2-decimal percentage agreement (rejects e.g. 92.71% vs 92.66%)."""
    return any(
        abs(pct_val - round(ref * 100.0, 2)) <= 1e-9 or abs(pct_val - ref * 100.0) <= 1e-9
        for ref in authorized_probs
    )


def _matches_scalar_exact(val: float, authorized_scalars: list[float]) -> bool:
    """Require exact scalar agreement (handles e.g. kappa=0.555 canonically)."""
    return any(
        abs(val - round(ref, 6)) <= 1e-9 or abs(val - ref) <= 1e-9
        for ref in authorized_scalars
    )


def verify_grounded_text(
    text: str,
    evidence: tuple[Evidence, ...],
    comparison: CompareResponse | None,
    *,
    timezone_name: str | None = None,
) -> GroundingReport:
    """Enforce Invariant D6 on response prose: exact canonical values, no false claims."""
    reasons: list[str] = []
    if not text.strip():
        return GroundingReport(ok=False, reasons=("Empty response text.",))

    tz_name = timezone_name or (comparison.timezone if comparison is not None else None)
    cny_vals, prob_vals, scalar_vals, iso_vals, date_vals, clock_vals = _collect_authorized_sets(
        evidence, tz_name
    )

    # 1. Commercial action safety check (GND-03).
    for pattern in _COMMERCIAL_CLAIM_PATTERNS:
        if pattern.search(text):
            reasons.append("Text falsely claims a commercial ticket/hotel transaction executed.")
            break

    # 2. Policy recommendation consistency & abort distinction.
    if comparison is not None:
        expected_rec = comparison.policy.recommendation
        lower_text = text.lower()
        for other_rec in _ALL_RECOMMENDATIONS:
            if other_rec != expected_rec and other_rec in text and expected_rec not in text:
                reasons.append(
                    f"Text references {other_rec} without expected {expected_rec}."
                )
                break
        for other_rec, phrases in _RECOMMENDATION_DIRECTIVES.items():
            if other_rec == expected_rec:
                continue
            for phrase in phrases:
                if phrase.lower() in lower_text:
                    reasons.append(
                        f"Text contradicts recommendation {expected_rec} with {phrase!r}."
                    )
                    break

        if comparison.policy.metrics.abort_prob > 0.0:
            has_abort = any(p.search(text) for p in _ABORT_MENTION_PATTERNS)
            has_distinction = any(p.search(text) for p in _ABORT_DISTINCTION_PATTERNS)
            if not has_abort or not has_distinction:
                reasons.append(
                    "abort_prob > 0 requires explicit distinction between intentional abandonment "
                    "and successful arrival."
                )

    # 3. Verify timestamps, dates, clocks, percentages, CNY amounts, and standalone numbers.
    working = text

    for match in _ISO_TS_RE.finditer(working):
        ts_str = match.group(0)
        if ts_str not in iso_vals:
            reasons.append(f"Ungrounded ISO timestamp: {ts_str}")
    working = _ISO_TS_RE.sub(" ", working)

    for match in _DATE_RE.finditer(working):
        date_str = match.group(0)
        if date_str not in date_vals:
            reasons.append(f"Ungrounded date: {date_str}")
    working = _DATE_RE.sub(" ", working)

    for match in _CLOCK_RE.finditer(working):
        clock_str = match.group(0)
        if clock_str not in clock_vals:
            reasons.append(f"Ungrounded clock time: {clock_str}")
    working = _CLOCK_RE.sub(" ", working)

    # Strip known identifier tokens (e.g. snap_..., ev_..., case_a, 12306).
    working = _ID_TOKEN_RE.sub(" ", working)

    for match in _PERCENT_RE.finditer(working):
        val = _parse_float(match.group(1))
        if not _matches_prob_pct_exact(val, prob_vals):
            reasons.append(f"Ungrounded percentage: {match.group(0)}")
    working = _PERCENT_RE.sub(" ", working)

    for pattern in (_CNY_PREFIX_RE, _CNY_SUFFIX_RE):
        for match in pattern.finditer(working):
            val = _parse_float(match.group(1))
            if not _matches_cny_exact(val, cny_vals):
                reasons.append(f"Ungrounded CNY amount: {match.group(0)}")
        working = pattern.sub(" ", working)

    for match in _PLAIN_NUM_RE.finditer(working):
        val = _parse_float(match.group(1))
        if not (
            _matches_cny_exact(val, cny_vals)
            or _matches_scalar_exact(val, scalar_vals)
            or _matches_scalar_exact(val, prob_vals)
        ):
            reasons.append(f"Ungrounded numeric value: {match.group(1)}")

    return GroundingReport(ok=len(reasons) == 0, reasons=tuple(reasons))
