"""Dual-mode grounded advisor orchestrator for TripGuard (Invariant D6)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx

from tripguard.agent.grounding import (
    TypedClaimSelection,
    extract_compare_evidence,
    extract_fee_cliff_evidence,
    format_canonical_cny,
    format_canonical_pct,
    format_canonical_scalar,
    format_evidence_claim,
    format_local_time,
    parse_and_validate_online_claim_plan,
    verify_evidence_pointers,
    verify_grounded_text,
)
from tripguard.agent.tools import ToolRegistry
from tripguard.contracts import (
    ChatRequest,
    ChatResponse,
    CompareResponse,
    Evidence,
    FeeCliffResponse,
    Recommendation,
    ReplanRequest,
    ReplanResponse,
    Version,
)
from tripguard.protocol import InvariantViolationError, TripGuardServiceProtocol

_CLAUSE_SPLIT_RE = re.compile(r"[,，。;；!！?？\n]")
_CN_NEGATION_RE = re.compile(
    r"(?:还没|没有|尚未|并未|不要|先别|别|暂不|不想|无需|无须|未曾|不打算)"
)
_EN_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|"
    r"(?:do|does|did|have|has|had|will|would|can|could|is|are|was|were)\s+not|"
    r"(?:don|doesn|didn|haven|hasn|hadn|won|wouldn|can|couldn|isn|aren|wasn|weren)['’]t)\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"(?:吗|呢|要不要|该不该|是否|应该|还是|吗？|\?|should i|whether|if i|what if)",
    re.IGNORECASE,
)
_COMMERCIAL_ACTION_RE = re.compile(
    r"(?:帮我(?:退票|改签|订票|购票|买票|取消酒店)|立即(?:退票|改签|订票|购票)|"
    r"\b(?:book|purchase|buy|refund|cancel|rebook)\s+(?:my|the)\s+(?:ticket|train|flight|hotel)\b)",
    re.IGNORECASE,
)
_PERSIST_ACTION_RE = re.compile(
    r"(?:帮我(?:保存|持久化|写入|更新计划)|保存(?:我的|当前)?(?:方案|计划)|"
    r"\b(?:persist|save|commit)\s+(?:(?:my|our|this|the|current)\s+)?(?:plan|replan|revision)\b)",
    re.IGNORECASE,
)

_INTENT_CLIFF_RE = re.compile(
    r"(?:悬崖|费率|手续费|退票费|改签费|酒店|几点前|截止|时间窗|cliff|fee|deadline|cutoff|when)",
    re.IGNORECASE,
)
_INTENT_CORR_RE = re.compile(
    r"(?:关联|相关|风暴|枢纽|后验|贝叶斯|kappa|κ|独立|spillover|correlat|posterior|bayes|hub)",
    re.IGNORECASE,
)
_INTENT_COMPARE_RE = re.compile(
    r"(?:对比|比较|帕累托|方案|备选|打车|网约车|地铁|接驳|止损|放弃|"
    r"compare|pareto|strateg|taxi|rebook|abort|hold|feeder)",
    re.IGNORECASE,
)
_INTENT_BREAKDOWN_RE = re.compile(
    r"(?:明细|拆解|构成|现金|分布|概率|准点|滞留|breakdown|cash|pmf|probab|strand|risk)",
    re.IGNORECASE,
)

_REC_LABELS_ZH: dict[Recommendation, str] = {
    "HOLD": "维持当前原方案 (HOLD)",
    "HOLD_UNTIL_CLIFF": "观望至费率悬崖再决策 (HOLD_UNTIL_CLIFF)",
    "REBOOK_NOW": "立即改签备选班次 (REBOOK_NOW)",
    "SWITCH_FEEDER": "立即切换接驳方式 (SWITCH_FEEDER)",
    "CANCEL_DOWNSTREAM": "先取消下游酒店止损 (CANCEL_DOWNSTREAM)",
    "ABORT_MIN_LOSS": "主动放弃行程止损 (ABORT_MIN_LOSS)",
}

_REC_LABELS_EN: dict[Recommendation, str] = {
    "HOLD": "Hold current itinerary (HOLD)",
    "HOLD_UNTIL_CLIFF": "Hold until the fee cliff (HOLD_UNTIL_CLIFF)",
    "REBOOK_NOW": "Rebook backup service now (REBOOK_NOW)",
    "SWITCH_FEEDER": "Switch feeder leg now (SWITCH_FEEDER)",
    "CANCEL_DOWNSTREAM": "Cancel downstream hotel now (CANCEL_DOWNSTREAM)",
    "ABORT_MIN_LOSS": "Abort trip to minimize loss (ABORT_MIN_LOSS)",
}

_STRAT_LABELS_ZH: dict[str, str] = {
    "HOLD_FOREVER": "硬扛原方案 (HOLD_FOREVER)",
    "REBOOK_BACKUP": "立即改签备选 (REBOOK_BACKUP)",
    "SWITCH_FEEDER": "切换接驳方式 (SWITCH_FEEDER)",
    "CANCEL_DOWNSTREAM": "提前取消酒店 (CANCEL_DOWNSTREAM)",
    "ABORT_MIN_LOSS": "主动放弃止损 (ABORT_MIN_LOSS)",
    "OPTIMAL": "最优动态策略 (OPTIMAL)",
}

_MAX_SNAPSHOT_RETRIES = 3


@dataclass(frozen=True)
class LLMConfig:
    """Optional OpenAI-compatible chat-completions configuration."""

    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout_s: float = 20.0

    @classmethod
    def from_env(cls) -> LLMConfig | None:
        api_key = os.environ.get("TRIPGUARD_LLM_API_KEY", "").strip()
        if not api_key:
            return None
        base_url = os.environ.get("TRIPGUARD_LLM_BASE_URL", "https://api.openai.com/v1").strip()
        model = os.environ.get("TRIPGUARD_LLM_MODEL", "gpt-4o-mini").strip()
        timeout_raw = os.environ.get("TRIPGUARD_LLM_TIMEOUT_S", "20.0").strip()
        try:
            timeout_s = max(1.0, float(timeout_raw))
        except ValueError:
            timeout_s = 20.0
        return cls(api_key=api_key, base_url=base_url.rstrip("/"), model=model, timeout_s=timeout_s)


@dataclass(frozen=True)
class ToolTrace:
    """Execution record emitted into SSE tool_start / tool_result frames."""

    call_id: str
    tool: str
    ok: bool
    snapshot_id: str | None


@dataclass(frozen=True)
class ChatExecutionResult:
    """Full orchestrator output backing both JSON and SSE responses identically."""

    response: ChatResponse
    traces: tuple[ToolTrace, ...]
    replaced_online_output: bool = False


def _clause_prefix_before(text: str, start_idx: int) -> str:
    """Return text in the current clause preceding start_idx (scoped by punctuation)."""
    window = text[:start_idx]
    last_sep = -1
    for sep_match in _CLAUSE_SPLIT_RE.finditer(window):
        last_sep = sep_match.end()
    clause_prefix = window[last_sep:] if last_sep >= 0 else window
    return clause_prefix[-32:]


def _has_negation_in_clause(text: str, start_idx: int) -> bool:
    prefix = _clause_prefix_before(text, start_idx)
    return bool(_CN_NEGATION_RE.search(prefix) or _EN_NEGATION_RE.search(prefix))


def detect_write_intent(message: str) -> tuple[bool, bool]:
    """Return (asks_commercial_action, asks_plan_persist), honoring clause-scoped negations."""
    asks_commercial = False
    for m in _COMMERCIAL_ACTION_RE.finditer(message):
        clause_after = message[m.end() : m.end() + 8]
        clause_around = _clause_prefix_before(message, m.start()) + message[m.start() : m.end()]
        if not _has_negation_in_clause(message, m.start()) and not _QUESTION_RE.search(
            clause_around + clause_after
        ):
            asks_commercial = True
            break

    asks_persist = False
    for m in _PERSIST_ACTION_RE.finditer(message):
        clause_after = message[m.end() : m.end() + 8]
        clause_around = _clause_prefix_before(message, m.start()) + message[m.start() : m.end()]
        if not _has_negation_in_clause(message, m.start()) and not _QUESTION_RE.search(
            clause_around + clause_after
        ):
            asks_persist = True
            break

    return asks_commercial, asks_persist


def classify_intents(message: str) -> set[str]:
    """Deterministic Chinese/English intent classifier."""
    intents: set[str] = set()
    if _INTENT_CLIFF_RE.search(message):
        intents.add("fee_cliff")
    if _INTENT_CORR_RE.search(message):
        intents.add("correlation")
    if _INTENT_COMPARE_RE.search(message):
        intents.add("compare")
    if _INTENT_BREAKDOWN_RE.search(message):
        intents.add("breakdown")
    if not intents:
        intents.add("overview")
    return intents


def _build_source_args(request: ChatRequest, *, include_kappa: bool = True) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if request.scenario_id is not None:
        args["scenario_id"] = request.scenario_id
    elif request.trip is not None:
        args["trip"] = request.trip.model_dump(mode="json")
    elif request.plan_id is not None:
        args["plan_id"] = request.plan_id
    if include_kappa and request.kappa is not None:
        args["kappa"] = request.kappa
    return args


def _render_validated_claim_plan(
    *,
    locale: str,
    comparison: CompareResponse,
    validated_claims: tuple[tuple[TypedClaimSelection, Evidence], ...],
    was_stale: bool,
    asks_commercial: bool,
    asks_persist: bool,
) -> str:
    """Deterministically render an online model's validated typed claim selections (P0-02)."""
    policy = comparison.policy
    metrics = policy.metrics
    tz_name = comparison.timezone
    lines: list[str] = []

    if locale == "en-US":
        if was_stale:
            lines.append(
                "Stored plan had newer observations; recomputed a fresh read-only preview "
                "without mutating saved state."
            )
        lines.append(f"Recommendation: {_REC_LABELS_EN[policy.recommendation]}.")
        for claim, ev in validated_claims:
            val_str = format_evidence_claim(ev, claim.format, tz_name)
            lines.append(f"- {claim.strategy} {claim.metric}: {val_str}")
        if metrics.abort_prob > 0.0:
            lines.append(
                f"Note: abort probability is {format_canonical_pct(metrics.abort_prob)}. "
                "This represents intentional trip abandonment to minimize loss, not a "
                "successful or on-time arrival."
            )
        lines.append(
            "Safety notice: simulated read-only analysis; TripGuard never executes real "
            "commercial ticket bookings, changes, cancellations, or refunds."
        )
        return "\n".join(lines)

    if was_stale:
        lines.append("检测到已保存计划存在新观测更新，已按最新状态重新预览测算（未修改已保存计划）。")
    lines.append(f"核心建议：{_REC_LABELS_ZH[policy.recommendation]}。")
    for claim, ev in validated_claims:
        val_str = format_evidence_claim(ev, claim.format, tz_name)
        lines.append(f"- {claim.strategy} {claim.metric}：{val_str}")
    if metrics.abort_prob > 0.0:
        lines.append(
            f"注意：该策略包含主动放弃行程概率 {format_canonical_pct(metrics.abort_prob)}，"
            "这是主动放弃行程止损以锁定可控成本，并非成功到达或准点抵达。"
        )
    if asks_commercial:
        lines.append(
            "安全提示：当前对话接口为严格只读模式，TripGuard 仅做概率测算与方案推演，"
            "不会实际为您执行任何真实车票/机票或酒店的购票、改签或退票交易。"
        )
    elif asks_persist:
        lines.append(
            "只读提示：对话接口不会直接修改已保存计划；如需持久化更新 TripGuard 计划版本，"
            "请显式调用 /api/agent/replan 并传入 persist=true 及 CAS 版本号。"
        )
    else:
        lines.append("说明：以上为基于当前引擎快照的只读模拟推演，未执行任何真实票务交易。")
    return "\n".join(lines)


def build_fail_closed_summary(locale: str, comparison: CompareResponse) -> str:
    """Minimal separately validated fail-closed fallback text (P0-02)."""
    policy = comparison.policy
    metrics = policy.metrics
    if locale == "en-US":
        lines = [
            f"Recommendation: {_REC_LABELS_EN[policy.recommendation]}.",
            (
                f"Expected loss {format_canonical_cny(metrics.expected_loss_cny)}, "
                f"on-time probability {format_canonical_pct(metrics.on_time_prob)}."
            ),
        ]
        if metrics.abort_prob > 0.0:
            lines.append(
                f"Abort probability is {format_canonical_pct(metrics.abort_prob)} "
                "(intentional trip abandonment, not a successful arrival)."
            )
        lines.append("Simulated read-only analysis; no commercial tickets were transacted.")
        return "\n".join(lines)

    lines = [
        f"核心建议：{_REC_LABELS_ZH[policy.recommendation]}。",
        (
            f"最优预期总损失 {format_canonical_cny(metrics.expected_loss_cny)}，"
            f"准点率 {format_canonical_pct(metrics.on_time_prob)}。"
        ),
    ]
    if metrics.abort_prob > 0.0:
        lines.append(
            f"主动放弃行程概率 {format_canonical_pct(metrics.abort_prob)}，"
            "这是主动放弃行程止损，并非成功到达。"
        )
    lines.append("说明：以上为只读模拟推演，未执行任何真实票务交易。")
    return "\n".join(lines)


def synthesize_grounded_text(
    *,
    locale: str,
    comparison: CompareResponse,
    fee_cliff_res: FeeCliffResponse | None,
    intents: set[str],
    was_stale: bool,
    asks_commercial: bool,
    asks_persist: bool,
) -> str:
    """Build 100% deterministic prose where every numeric/time claim maps to Evidence."""
    policy = comparison.policy
    metrics = policy.metrics
    tz_name = comparison.timezone
    strat_map = {s.strategy: s for s in comparison.strategies}

    if locale == "en-US":
        return _synthesize_en(
            comparison=comparison,
            fee_cliff_res=fee_cliff_res,
            intents=intents,
            was_stale=was_stale,
            asks_commercial=asks_commercial,
            asks_persist=asks_persist,
            strat_map=strat_map,
            tz_name=tz_name,
        )

    lines: list[str] = []
    rec_label = _REC_LABELS_ZH[policy.recommendation]
    if was_stale:
        lines.append("检测到已保存计划存在新观测更新，已按最新状态重新预览测算（未修改已保存计划）。")

    if policy.decision_cliff_at is not None:
        cliff_iso = comparison.model_dump(mode="json")["policy"]["decision_cliff_at"]
        cliff_local = format_local_time(cliff_iso, tz_name)
        lines.append(
            f"核心建议：{rec_label}；关键决策悬崖时刻为当地时间 {cliff_local}（UTC {cliff_iso}）。"
        )
    else:
        lines.append(f"核心建议：{rec_label}。")

    lines.append(
        f"最优策略预期总损失 {format_canonical_cny(metrics.expected_loss_cny)}（其中现金损失 "
        f"{format_canonical_cny(metrics.expected_cash_loss_cny)}），准点率 "
        f"{format_canonical_pct(metrics.on_time_prob)}，滞留风险 "
        f"{format_canonical_pct(metrics.strand_prob)}。"
    )

    if metrics.abort_prob > 0.0:
        lines.append(
            f"注意：该策略包含主动放弃行程概率 {format_canonical_pct(metrics.abort_prob)}，"
            "这是主动放弃行程止损以锁定可控成本，并非成功到达或准点抵达。"
        )

    save_parts: list[str] = [
        f"较硬扛原方案节省 {format_canonical_cny(policy.savings_vs_hold_cny)}"
    ]
    if policy.savings_vs_panic_cny is not None:
        save_parts.append(
            f"较立刻盲目改签节省 {format_canonical_cny(policy.savings_vs_panic_cny)}"
        )
    lines.append("收益对比：" + "，".join(save_parts) + "。")

    if "compare" in intents or "overview" in intents or "breakdown" in intents:
        comp_items: list[str] = []
        for code in ("HOLD_FOREVER", "REBOOK_BACKUP", "SWITCH_FEEDER", "ABORT_MIN_LOSS"):
            if code in strat_map:
                st = strat_map[code]
                comp_items.append(
                    f"{_STRAT_LABELS_ZH[code]} 预期损失 "
                    f"{format_canonical_cny(st.metrics.expected_loss_cny)}、"
                    f"准点率 {format_canonical_pct(st.metrics.on_time_prob)}"
                )
        if comp_items:
            lines.append("候选策略对比：" + "；".join(comp_items) + "。")

    if "correlation" in intents:
        post = comparison.posterior
        lines.append(
            f"枢纽关联参数 κ 为 {format_canonical_scalar(post.kappa)}，当前贝叶斯后验中严重异常 "
            f"(severe) 概率为 {format_canonical_pct(post.posterior[3])}，极端异常 (extreme) "
            f"概率为 {format_canonical_pct(post.posterior[4])}。"
        )

    if "fee_cliff" in intents and fee_cliff_res is not None and fee_cliff_res.curve:
        cliff_iso = comparison.model_dump(mode="json")["policy"]["decision_cliff_at"]
        fc_payload = fee_cliff_res.model_dump(mode="json")
        target_pt = None
        for pt in fc_payload["curve"]:
            if cliff_iso is not None and pt["at"] == cliff_iso:
                target_pt = pt
                break
        if target_pt is None:
            target_pt = fc_payload["curve"][0]
        pt_local = format_local_time(target_pt["at"], tz_name)
        hotel_fee = float(target_pt["hotel_cancel_fee_cny"])
        fc_text = (
            f"费率悬崖节点 {pt_local}（UTC {target_pt['at']}）处，酒店取消罚金为 "
            f"{format_canonical_cny(hotel_fee)}，该时刻最优预期损失为 "
            f"{format_canonical_cny(float(target_pt['optimal']['expected_loss_cny']))}"
        )
        if target_pt.get("fee_cny") is not None:
            fc_text += f"，票务手续费为 {format_canonical_cny(float(target_pt['fee_cny']))}"
        lines.append(fc_text + "。")

    if asks_commercial:
        lines.append(
            "安全提示：当前对话接口为严格只读模式，TripGuard 仅做概率测算与方案推演，"
            "不会实际为您执行任何真实车票/机票或酒店的购票、改签或退票交易。"
        )
    elif asks_persist:
        lines.append(
            "只读提示：对话接口不会直接修改已保存计划；如需持久化更新 TripGuard 计划版本，"
            "请显式调用 /api/agent/replan 并传入 persist=true 及 CAS 版本号。"
        )
    else:
        lines.append("说明：以上为基于当前引擎快照的只读模拟推演，未执行任何真实票务交易。")

    return "\n".join(lines)


def _synthesize_en(
    *,
    comparison: CompareResponse,
    fee_cliff_res: FeeCliffResponse | None,
    intents: set[str],
    was_stale: bool,
    asks_commercial: bool,
    asks_persist: bool,
    strat_map: dict[str, Any],
    tz_name: str,
) -> str:
    policy = comparison.policy
    metrics = policy.metrics
    lines: list[str] = []

    if was_stale:
        lines.append(
            "Stored plan had newer observations; recomputed a fresh read-only preview without "
            "mutating saved state."
        )

    rec_label = _REC_LABELS_EN[policy.recommendation]
    if policy.decision_cliff_at is not None:
        cliff_iso = comparison.model_dump(mode="json")["policy"]["decision_cliff_at"]
        cliff_local = format_local_time(cliff_iso, tz_name)
        lines.append(
            f"Recommendation: {rec_label}; decision cliff at {cliff_local} local "
            f"(UTC {cliff_iso})."
        )
    else:
        lines.append(f"Recommendation: {rec_label}.")

    lines.append(
        f"Optimal policy expected total loss is "
        f"{format_canonical_cny(metrics.expected_loss_cny)} "
        f"(cash loss {format_canonical_cny(metrics.expected_cash_loss_cny)}), on-time probability "
        f"{format_canonical_pct(metrics.on_time_prob)}, stranding probability "
        f"{format_canonical_pct(metrics.strand_prob)}."
    )

    if metrics.abort_prob > 0.0:
        lines.append(
            f"Note: abort probability is {format_canonical_pct(metrics.abort_prob)}. This "
            "represents intentional trip abandonment to minimize loss, not a successful or "
            "on-time arrival."
        )

    save_parts = [f"{format_canonical_cny(policy.savings_vs_hold_cny)} vs HOLD_FOREVER"]
    if policy.savings_vs_panic_cny is not None:
        save_parts.append(
            f"{format_canonical_cny(policy.savings_vs_panic_cny)} vs immediate rebook"
        )
    lines.append("Savings: " + ", ".join(save_parts) + ".")

    if "compare" in intents or "overview" in intents or "breakdown" in intents:
        comp_items: list[str] = []
        for code in ("HOLD_FOREVER", "REBOOK_BACKUP", "SWITCH_FEEDER", "ABORT_MIN_LOSS"):
            if code in strat_map:
                st = strat_map[code]
                comp_items.append(
                    f"{code}: loss {format_canonical_cny(st.metrics.expected_loss_cny)}, "
                    f"on-time {format_canonical_pct(st.metrics.on_time_prob)}"
                )
        if comp_items:
            lines.append("Strategies: " + "; ".join(comp_items) + ".")

    if "correlation" in intents:
        post = comparison.posterior
        lines.append(
            f"Hub coupling kappa is {format_canonical_scalar(post.kappa)}; Bayesian posterior "
            f"assigns {format_canonical_pct(post.posterior[3])} to severe and "
            f"{format_canonical_pct(post.posterior[4])} to extreme."
        )

    if "fee_cliff" in intents and fee_cliff_res is not None and fee_cliff_res.curve:
        cliff_iso = comparison.model_dump(mode="json")["policy"]["decision_cliff_at"]
        fc_payload = fee_cliff_res.model_dump(mode="json")
        target_pt = next(
            (pt for pt in fc_payload["curve"] if cliff_iso is not None and pt["at"] == cliff_iso),
            fc_payload["curve"][0],
        )
        pt_local = format_local_time(target_pt["at"], tz_name)
        lines.append(
            f"At cliff point {pt_local} (UTC {target_pt['at']}), hotel cancellation penalty is "
            f"{format_canonical_cny(float(target_pt['hotel_cancel_fee_cny']))} and optimal "
            f"expected loss is "
            f"{format_canonical_cny(float(target_pt['optimal']['expected_loss_cny']))}."
        )

    if asks_commercial:
        lines.append(
            "Safety notice: /api/agent/chat is strictly read-only and TripGuard never executes "
            "real commercial ticket bookings, changes, cancellations, or refunds."
        )
    elif asks_persist:
        lines.append(
            "Read-only notice: chat never mutates stored plans. Call /api/agent/replan with "
            "persist=true and CAS counters to save a TripGuard plan revision."
        )
    else:
        lines.append("Note: simulated read-only analysis; no commercial tickets were transacted.")

    return "\n".join(lines)


class AgentOrchestrator:
    """Grounded dual-mode orchestrator backed exclusively by TripGuardServiceProtocol."""

    def __init__(
        self,
        service: TripGuardServiceProtocol,
        *,
        llm_config: LLMConfig | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._service = service
        self._registry = ToolRegistry(service)
        self._llm_config = llm_config if llm_config is not None else LLMConfig.from_env()
        self._http_client = http_client

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    async def replan(self, request: ReplanRequest) -> ReplanResponse:
        """Delegate replan directly to TripGuardServiceProtocol preserving CAS/idempotency."""
        return await self._service.replan(request)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Run grounded read-only advisory and return ChatResponse."""
        execution = await self.execute_chat(request)
        return execution.response

    async def execute_chat(
        self,
        request: ChatRequest,
        *,
        trace_sink: list[ToolTrace] | None = None,
    ) -> ChatExecutionResult:
        """Execute grounded tool calls pinned to a single snapshot and return ChatResponse."""
        intents = classify_intents(request.message)
        asks_commercial, asks_persist = detect_write_intent(request.message)

        traces: list[ToolTrace] = trace_sink if trace_sink is not None else []
        tool_payloads: dict[tuple[str, str], dict[str, Any]] = {}
        call_counter = 0

        def next_call_id() -> str:
            nonlocal call_counter
            call_counter += 1
            return f"c{call_counter}"

        async def run_bound_tool(
            tool_name: str,
            extra_args: dict[str, Any] | None = None,
        ) -> tuple[Any, dict[str, Any]]:
            cid = next_call_id()
            # Server-side bind source & kappa; never allow untrusted overrides or mutations.
            if tool_name in ("evaluate_itinerary", "compare_strategies", "fee_cliff"):
                args = _build_source_args(request, include_kappa=True)
                if extra_args and tool_name == "evaluate_itinerary" and "strategy" in extra_args:
                    args["strategy"] = extra_args["strategy"]
            elif tool_name == "replan":
                args = _build_source_args(request, include_kappa=False)
                args["events"] = []
                args["persist"] = False
            elif tool_name == "list_scenarios":
                args = {}
            elif tool_name == "get_scenario" and request.scenario_id is not None:
                args = {"scenario_id": request.scenario_id}
            else:
                raise PermissionError(f"Tool {tool_name!r} is not permitted in read-only chat.")

            try:
                dto, payload = await self._registry.call_tool(tool_name, args)
            except Exception:
                traces.append(ToolTrace(call_id=cid, tool=tool_name, ok=False, snapshot_id=None))
                raise

            snap_id = payload.get("version", {}).get("snapshot_id")
            traces.append(ToolTrace(call_id=cid, tool=tool_name, ok=True, snapshot_id=snap_id))
            if isinstance(snap_id, str):
                tool_payloads[(tool_name, snap_id)] = payload
            return dto, payload

        comparison: CompareResponse | None = None
        compare_payload: dict[str, Any] | None = None
        fee_cliff_res: FeeCliffResponse | None = None
        fee_cliff_payload: dict[str, Any] | None = None
        was_stale = False
        online_candidate_text: str | None = None
        online_tool_calls = 0

        if self._llm_config is not None:
            (
                online_candidate_text,
                online_tool_calls,
                comparison,
                compare_payload,
                fee_cliff_res,
                fee_cliff_payload,
            ) = await self._run_online_llm(request, run_bound_tool)

        # Pin compare_strategies + fee_cliff to a single immutable snapshot (P1-11).
        for _attempt in range(_MAX_SNAPSHOT_RETRIES):
            if comparison is None:
                comparison, compare_payload = await run_bound_tool("compare_strategies")

            if comparison.version.stale and request.plan_id is not None and request.kappa is None:
                was_stale = True
                replan_dto, _replan_payload = await run_bound_tool("replan")
                assert isinstance(replan_dto, ReplanResponse)
                comparison = replan_dto.comparison
                compare_payload = comparison.model_dump(mode="json")
                fee_cliff_res = replan_dto.fee_cliff
                fee_cliff_payload = fee_cliff_res.model_dump(mode="json")
                tool_payloads[("compare_strategies", comparison.version.snapshot_id)] = (
                    compare_payload
                )
                tool_payloads[("fee_cliff", fee_cliff_res.version.snapshot_id)] = fee_cliff_payload
            elif comparison.version.stale:
                was_stale = True

            need_fee_cliff = (
                "fee_cliff" in intents or comparison.policy.recommendation == "HOLD_UNTIL_CLIFF"
            )
            if need_fee_cliff and fee_cliff_res is None:
                fee_cliff_res, fee_cliff_payload = await run_bound_tool("fee_cliff")

            # Check snapshot agreement across compare and fee_cliff.
            if (
                fee_cliff_res is not None
                and fee_cliff_res.version.snapshot_id != comparison.version.snapshot_id
            ):
                # Concurrent write invalidated snapshot parity; retry full read sequence.
                comparison = None
                compare_payload = None
                fee_cliff_res = None
                fee_cliff_payload = None
                continue
            break

        # Hard guard: never mix documents from two different snapshots (P1-11).
        if comparison is None or compare_payload is None:
            comparison, compare_payload = await run_bound_tool("compare_strategies")
        if (
            fee_cliff_res is not None
            and fee_cliff_res.version.snapshot_id != comparison.version.snapshot_id
        ):
            fee_cliff_res = None
            fee_cliff_payload = None

        version: Version = comparison.version
        snapshot_id = version.snapshot_id

        # Extract RFC 6901 Evidence bound strictly to snapshot_id.
        ev_list: list[Evidence] = list(
            extract_compare_evidence(compare_payload, snapshot_id, tool="compare_strategies")
        )
        if fee_cliff_payload is not None and fee_cliff_res is not None:
            ev_list.extend(
                extract_fee_cliff_evidence(fee_cliff_payload, snapshot_id, tool="fee_cliff")
            )
        evidence = tuple(ev_list)

        ptr_report = verify_evidence_pointers(evidence, tool_payloads, snapshot_id)
        if not ptr_report.ok:
            raise InvariantViolationError(
                "Evidence pointer verification failed.",
                details={"reasons": list(ptr_report.reasons)},
            )

        deterministic_text = synthesize_grounded_text(
            locale=request.locale,
            comparison=comparison,
            fee_cliff_res=fee_cliff_res,
            intents=intents,
            was_stale=was_stale,
            asks_commercial=asks_commercial,
            asks_persist=asks_persist,
        )

        # P0-02: online output MUST be a validated typed claim selection rendered deterministically.
        final_text = deterministic_text
        replaced_online = False
        if online_candidate_text is not None:
            if online_tool_calls == 0 or was_stale:
                replaced_online = True
            else:
                plan, validated_claims, _reasons = parse_and_validate_online_claim_plan(
                    online_candidate_text,
                    evidence,
                    comparison,
                )
                if plan is not None and validated_claims:
                    final_text = _render_validated_claim_plan(
                        locale=request.locale,
                        comparison=comparison,
                        validated_claims=validated_claims,
                        was_stale=was_stale,
                        asks_commercial=asks_commercial,
                        asks_persist=asks_persist,
                    )
                else:
                    replaced_online = True

        # Fail-closed final verification (P0-02): never fail open on unverified prose.
        final_report = verify_grounded_text(
            final_text,
            evidence,
            comparison,
            timezone_name=comparison.timezone,
        )
        if not final_report.ok:
            replaced_online = replaced_online or (online_candidate_text is not None)
            safe_text = build_fail_closed_summary(request.locale, comparison)
            safe_report = verify_grounded_text(
                safe_text,
                evidence,
                comparison,
                timezone_name=comparison.timezone,
            )
            if not safe_report.ok:
                raise InvariantViolationError(
                    "Fail-closed grounding check rejected response.",
                    details={"reasons": list(safe_report.reasons)},
                )
            final_text = safe_text

        response = ChatResponse(
            version=version,
            text=final_text,
            recommendation=comparison.policy.recommendation,
            evidence=evidence,
            comparison=comparison,
        )
        return ChatExecutionResult(
            response=response,
            traces=tuple(traces),
            replaced_online_output=replaced_online,
        )

    async def _run_online_llm(
        self,
        request: ChatRequest,
        run_bound_tool: Any,
    ) -> tuple[
        str | None,
        int,
        CompareResponse | None,
        dict[str, Any] | None,
        FeeCliffResponse | None,
        dict[str, Any] | None,
    ]:
        """Run optional OpenAI-compatible tool-calling loop with typed claim output contract."""
        assert self._llm_config is not None
        cfg = self._llm_config
        system_prompt = (
            "You are TripGuard Copilot. Call read-only tools first, then respond ONLY with a "
            "JSON object matching {\"recommendation\": <enum>, \"claims\": [{\"strategy\": "
            "<strategy_or_POLICY_or_POSTERIOR_or_FEE_CLIFF>, \"metric\": <field>, "
            "\"pointer\": <RFC6901_pointer>, \"format\": \"cny\"|\"pct\"|\"utc\"|\"scalar\", "
            "\"display_value\": <optional_canonical_str>}]}. Never invent values or claim any "
            "real commercial ticket transaction occurred."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": request.message},
        ]
        tools = self._registry.openai_tool_definitions(read_only_only=True)

        comparison: CompareResponse | None = None
        compare_payload: dict[str, Any] | None = None
        fee_cliff_res: FeeCliffResponse | None = None
        fee_cliff_payload: dict[str, Any] | None = None
        tool_call_count = 0

        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=cfg.timeout_s)
        try:
            for _step in range(3):
                resp = await client.post(
                    f"{cfg.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {cfg.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": cfg.model,
                        "messages": messages,
                        "tools": tools,
                        "tool_choice": "auto",
                        "temperature": 0.0,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
                choice = body["choices"][0]["message"]
                tool_calls = choice.get("tool_calls") or []
                if not tool_calls:
                    content = choice.get("content")
                    return (
                        str(content) if isinstance(content, str) else None,
                        tool_call_count,
                        comparison,
                        compare_payload,
                        fee_cliff_res,
                        fee_cliff_payload,
                    )

                messages.append(choice)
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    fn_name = str(fn.get("name", ""))
                    raw_args_str = fn.get("arguments", "{}")
                    try:
                        parsed_args = (
                            json.loads(raw_args_str) if isinstance(raw_args_str, str) else {}
                        )
                    except json.JSONDecodeError:
                        parsed_args = {}

                    # Block any non-read-only tool attempted by online model.
                    if fn_name not in (
                        "list_scenarios",
                        "get_scenario",
                        "evaluate_itinerary",
                        "compare_strategies",
                        "fee_cliff",
                    ):
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", "blocked"),
                                "content": json.dumps(
                                    {
                                        "error": {
                                            "code": "ACTION_UNAVAILABLE",
                                            "message": "Read-only chat blocks mutating tools.",
                                            "details": {},
                                        }
                                    }
                                ),
                            }
                        )
                        continue

                    dto, payload = await run_bound_tool(
                        fn_name,
                        parsed_args if isinstance(parsed_args, dict) else None,
                    )
                    tool_call_count += 1
                    if fn_name == "compare_strategies" and isinstance(dto, CompareResponse):
                        comparison = dto
                        compare_payload = payload
                    elif fn_name == "fee_cliff" and isinstance(dto, FeeCliffResponse):
                        fee_cliff_res = dto
                        fee_cliff_payload = payload

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"tc_{tool_call_count}"),
                            "content": json.dumps(
                                payload,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                allow_nan=False,
                            ),
                        }
                    )
        except Exception:
            # Graceful fallback to deterministic grounded advisor on any LLM transport/parse fault.
            return (
                None,
                tool_call_count,
                comparison,
                compare_payload,
                fee_cliff_res,
                fee_cliff_payload,
            )
        finally:
            if owns_client:
                await client.aclose()

        return (
            None,
            tool_call_count,
            comparison,
            compare_payload,
            fee_cliff_res,
            fee_cliff_payload,
        )
