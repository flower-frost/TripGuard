"""Tests for Invariant D6 grounding (GND-01, GND-02, GND-03) and Phase 3 audit regressions."""

from __future__ import annotations

import json

import httpx
import pytest

from tripguard.agent.grounding import (
    build_pointer,
    escape_pointer_token,
    resolve_pointer,
    verify_grounded_text,
)
from tripguard.agent.orchestrator import AgentOrchestrator, LLMConfig, detect_write_intent
from tripguard.contracts import ChatRequest, CompareRequest, FeeCliffRequest, ScenarioId

from .conftest import StubTripGuardService


def test_gnd_01_rfc6901_pointer_resolution_and_escaping() -> None:
    doc = {
        "a/b": {"c~d": [10, 20, {"value": 3.14}]},
        "": "empty-key",
    }
    assert escape_pointer_token("a/b") == "a~1b"
    assert escape_pointer_token("c~d") == "c~0d"
    ptr = build_pointer("a/b", "c~d", 2, "value")
    assert ptr == "/a~1b/c~0d/2/value"
    assert resolve_pointer(doc, ptr) == 3.14
    assert resolve_pointer(doc, "") == doc
    assert resolve_pointer(doc, "/") == "empty-key"

    with pytest.raises(ValueError):
        resolve_pointer(doc, "no-leading-slash")
    with pytest.raises(IndexError):
        resolve_pointer(doc, "/a~1b/c~0d/01")
    with pytest.raises(KeyError):
        resolve_pointer(doc, "/missing")


@pytest.mark.parametrize(
    ("scenario_id", "expected_rec", "locale", "message"),
    [
        (
            "case_a_fee_cliff_window",
            "HOLD_UNTIL_CLIFF",
            "zh-CN",
            "费率悬崖是几点？应该等还是改签？",
        ),
        ("case_a_fee_cliff_window", "HOLD_UNTIL_CLIFF", "en-US", "When is the fee cliff?"),
        (
            "case_b_correlated_hub_flip",
            "REBOOK_NOW",
            "zh-CN",
            "枢纽风暴关联后验如何？需要改签吗？",
        ),
        ("case_c_feeder_rescue", "SWITCH_FEEDER", "zh-CN", "对比地铁和网约车接驳方案的预期损失"),
        ("case_d_stranding_min_loss", "ABORT_MIN_LOSS", "zh-CN", "现在继续硬扛还是直接止损放弃？"),
        ("case_d_stranding_min_loss", "ABORT_MIN_LOSS", "en-US", "Should I hold or abort now?"),
    ],
)
async def test_gnd_01_all_golden_cases_grounded_evidence(
    stub_service: StubTripGuardService,
    scenario_id: ScenarioId,
    expected_rec: str,
    locale: str,
    message: str,
) -> None:
    orchestrator = AgentOrchestrator(stub_service)
    resp = await orchestrator.chat(
        ChatRequest(scenario_id=scenario_id, message=message, locale=locale)  # type: ignore[arg-type]
    )

    assert resp.recommendation == expected_rec
    assert resp.comparison is not None
    assert resp.evidence
    assert stub_service.mutated_calls == 0

    compare_payload = resp.comparison.model_dump(mode="json")
    for ev in resp.evidence:
        assert ev.snapshot_id == resp.version.snapshot_id
        if ev.pointer == "/posterior/kappa":
            assert ev.unit == "text"
        if ev.tool == "compare_strategies":
            resolved = resolve_pointer(compare_payload, ev.pointer)
            if isinstance(ev.value, float):
                assert abs(float(resolved) - ev.value) < 1e-9
            else:
                assert resolved == ev.value

    report = verify_grounded_text(
        resp.text,
        resp.evidence,
        resp.comparison,
        timezone_name=resp.comparison.timezone,
    )
    assert report.ok, f"D6 grounding failed: {report.reasons}\nText:\n{resp.text}"


async def test_p0_02_kappa_0555_canonical_scalar_no_fail_open(
    stub_service: StubTripGuardService,
) -> None:
    orchestrator = AgentOrchestrator(stub_service)
    resp = await orchestrator.chat(
        ChatRequest(
            scenario_id="case_a_fee_cliff_window",
            kappa=0.555,
            message="kappa fee",
            locale="en-US",
        )
    )
    assert "0.555" in resp.text
    kappa_ev = next(ev for ev in resp.evidence if ev.pointer == "/posterior/kappa")
    assert kappa_ev.unit == "text"
    assert kappa_ev.value == 0.555
    report = verify_grounded_text(resp.text, resp.evidence, resp.comparison)
    assert report.ok, report.reasons


async def test_gnd_02_stale_plan_recomputes_before_answering(
    stub_service: StubTripGuardService,
) -> None:
    orchestrator = AgentOrchestrator(stub_service)
    execution = await orchestrator.execute_chat(
        ChatRequest(plan_id="plan_stale", message="现在给我最新的改签建议")
    )

    assert stub_service.replan_calls == 1
    assert stub_service.mutated_calls == 0
    assert execution.response.version.stale is False
    assert execution.response.recommendation == "REBOOK_NOW"
    assert any(t.tool == "replan" and t.ok for t in execution.traces)

    report = verify_grounded_text(
        execution.response.text,
        execution.response.evidence,
        execution.response.comparison,
    )
    assert report.ok, report.reasons


async def test_gnd_03_abort_distinction_and_p2_27b_write_intent_negations(
    stub_service: StubTripGuardService,
) -> None:
    # Chinese & English negations (including contractions and clause-scoping from P2-27b)
    assert detect_write_intent("我还没改签，现在该不该等？") == (False, False)
    assert detect_write_intent("尚未退票，帮我看看酒店费率悬崖") == (False, False)
    assert detect_write_intent("并未取消酒店，也不要保存计划") == (False, False)
    assert detect_write_intent("没有订票，请问要不要切换网约车？") == (False, False)
    assert detect_write_intent("I haven't refunded my ticket yet, should I wait?") == (False, False)
    assert detect_write_intent("I didn't cancel my ticket") == (False, False)

    # Explicit write intents (including P2-27b clause-scoped Chinese & English save-plan)
    assert detect_write_intent("立刻帮我退票") == (True, False)
    assert detect_write_intent("帮我保存新计划") == (False, True)
    assert detect_write_intent("Please save my plan") == (False, True)
    assert detect_write_intent("我还没决定，现在帮我退票") == (True, False)
    assert detect_write_intent("Please book my ticket now") == (True, False)

    orchestrator = AgentOrchestrator(stub_service)
    resp = await orchestrator.chat(
        ChatRequest(
            scenario_id="case_d_stranding_min_loss",
            message="立刻帮我退票并取消酒店",
            locale="zh-CN",
        )
    )
    assert stub_service.mutated_calls == 0
    assert resp.recommendation == "ABORT_MIN_LOSS"
    assert "并非成功到达" in resp.text
    assert "不会实际" in resp.text


@pytest.mark.parametrize(
    "adversarial_content",
    [
        "Your ticket was refunded successfully.",
        "退票已成功，退款已到账。",
        "Stay on the metro. Do not take a taxi.",
        "The taxi has a 21.94% chance of arriving on time.",
        "Taxi success probability is 92.71%.",
        "Taxi cost: ¥65.01.",
        # Misattributed typed claim: attributes HOLD_FOREVER's 21.94% to SWITCH_FEEDER!
        json.dumps(
            {
                "recommendation": "SWITCH_FEEDER",
                "claims": [
                    {
                        "strategy": "SWITCH_FEEDER",
                        "metric": "on_time_prob",
                        "pointer": "/strategies/0/metrics/on_time_prob",
                        "format": "pct",
                        "display_value": "21.94%",
                    }
                ],
            }
        ),
        # Rounding drift inside typed claim: 92.71% instead of canonical 92.66%!
        json.dumps(
            {
                "recommendation": "SWITCH_FEEDER",
                "claims": [
                    {
                        "strategy": "SWITCH_FEEDER",
                        "metric": "on_time_prob",
                        "pointer": "/strategies/1/metrics/on_time_prob",
                        "format": "pct",
                        "display_value": "92.71%",
                    }
                ],
            }
        ),
    ],
)
async def test_p0_02_adversarial_online_outputs_rejected_and_replaced(
    stub_service: StubTripGuardService,
    adversarial_content: str,
) -> None:
    step = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "compare_strategies",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": adversarial_content}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    orchestrator = AgentOrchestrator(
        stub_service,
        llm_config=LLMConfig(api_key="test-key", base_url="https://mock.local/v1"),
        http_client=client,
    )
    try:
        execution = await orchestrator.execute_chat(
            ChatRequest(scenario_id="case_c_feeder_rescue", message="Should I switch to taxi?")
        )
    finally:
        await client.aclose()

    assert execution.replaced_online_output is True
    assert execution.response.recommendation == "SWITCH_FEEDER"
    assert "refunded successfully" not in execution.response.text.lower()
    assert "退票已成功" not in execution.response.text
    assert "Stay on the metro" not in execution.response.text
    assert "92.71%" not in execution.response.text
    assert "65.01" not in execution.response.text
    report = verify_grounded_text(
        execution.response.text,
        execution.response.evidence,
        execution.response.comparison,
    )
    assert report.ok, report.reasons


async def test_gnd_01_online_llm_zero_tool_fabricated_numbers_replaced(
    stub_service: StubTripGuardService,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "建议立即改签，预期损失只需 ¥42.00，准点率 99.99%！",
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    orchestrator = AgentOrchestrator(
        stub_service,
        llm_config=LLMConfig(api_key="test-key", base_url="https://mock.local/v1"),
        http_client=client,
    )
    try:
        execution = await orchestrator.execute_chat(
            ChatRequest(scenario_id="case_a_fee_cliff_window", message="现在怎么选？")
        )
    finally:
        await client.aclose()

    assert execution.replaced_online_output is True
    assert "42.00" not in execution.response.text
    assert "99.99%" not in execution.response.text
    assert "HOLD_UNTIL_CLIFF" in execution.response.text
    assert "159.17" in execution.response.text


async def test_p0_02_online_llm_valid_typed_claim_plan_rendered_deterministically(
    stub_service: StubTripGuardService,
) -> None:
    step = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_write",
                                        "type": "function",
                                        "function": {
                                            "name": "report_disruption",
                                            "arguments": json.dumps({"persist": True}),
                                        },
                                    },
                                    {
                                        "id": "call_read",
                                        "type": "function",
                                        "function": {
                                            "name": "compare_strategies",
                                            # Attempt to hijack scenario_id; server rebinds it!
                                            "arguments": json.dumps(
                                                {"scenario_id": "case_d_stranding_min_loss"}
                                            ),
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                },
            )
        typed_plan = {
            "recommendation": "HOLD_UNTIL_CLIFF",
            "claims": [
                {
                    "strategy": "POLICY",
                    "metric": "expected_loss_cny",
                    "pointer": "/policy/metrics/expected_loss_cny",
                    "format": "cny",
                    "display_value": "¥159.17",
                },
                {
                    "strategy": "POLICY",
                    "metric": "on_time_prob",
                    "pointer": "/policy/metrics/on_time_prob",
                    "format": "pct",
                    "display_value": "88.56%",
                },
            ],
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(typed_plan)}}]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    orchestrator = AgentOrchestrator(
        stub_service,
        llm_config=LLMConfig(api_key="test-key", base_url="https://mock.local/v1"),
        http_client=client,
    )
    try:
        execution = await orchestrator.execute_chat(
            ChatRequest(scenario_id="case_a_fee_cliff_window", message="现在怎么做最优？")
        )
    finally:
        await client.aclose()

    assert stub_service.mutated_calls == 0
    assert stub_service.last_compare_request is not None
    assert stub_service.last_compare_request.scenario_id == "case_a_fee_cliff_window"
    assert execution.replaced_online_output is False
    assert "HOLD_UNTIL_CLIFF" in execution.response.text
    assert "¥159.17" in execution.response.text
    assert "88.56%" in execution.response.text
    assert "未执行任何真实票务交易" in execution.response.text


async def test_p1_11_concurrent_snapshot_change_retries_to_single_snapshot(
    stub_service: StubTripGuardService,
) -> None:
    """P1-11: compare + fee_cliff MUST pin to one immutable snapshot (never mix figures)."""
    original_fee_cliff = stub_service.fee_cliff
    flips_done = 0

    async def mutating_fee_cliff(req: FeeCliffRequest) -> object:
        nonlocal flips_done
        if flips_done == 0:
            flips_done += 1
            # Simulate a concurrent write mutating plan_cas between compare() and fee_cliff()!
            stub_service.plans["plan_cas"]["scenario_id"] = "case_b_correlated_hub_flip"
            stub_service.plans["plan_cas"]["state_seq"] = 2
            stub_service.plans["plan_cas"]["based_on_state_seq"] = 2
        return await original_fee_cliff(req)

    stub_service.fee_cliff = mutating_fee_cliff  # type: ignore[method-assign]

    orchestrator = AgentOrchestrator(stub_service)
    execution = await orchestrator.execute_chat(
        ChatRequest(plan_id="plan_cas", message="fee cliff?")
    )

    # Orchestrator retried to the consistent post-write snapshot (Case B, REBOOK_NOW, ¥596.93)
    # and NEVER mixed Case A's ¥159.17 with Case B's ¥596.93!
    assert execution.response.recommendation == "REBOOK_NOW"
    assert "159.17" not in execution.response.text
    assert "596.93" in execution.response.text
    assert all(
        ev.snapshot_id == execution.response.version.snapshot_id
        for ev in execution.response.evidence
    )
    report = verify_grounded_text(
        execution.response.text,
        execution.response.evidence,
        execution.response.comparison,
    )
    assert report.ok, report.reasons


async def test_p1_11_persistent_snapshot_mismatch_never_mixes_fee_cliff(
    stub_service: StubTripGuardService,
) -> None:
    """Even under continuous churn, mismatched fee_cliff is dropped rather than mixed."""
    original_compare = stub_service.compare
    original_fee_cliff = stub_service.fee_cliff

    async def always_a_compare(req: CompareRequest) -> object:
        return await original_compare(CompareRequest(scenario_id="case_a_fee_cliff_window"))

    async def always_b_fee_cliff(req: FeeCliffRequest) -> object:
        return await original_fee_cliff(FeeCliffRequest(scenario_id="case_b_correlated_hub_flip"))

    stub_service.compare = always_a_compare  # type: ignore[method-assign]
    stub_service.fee_cliff = always_b_fee_cliff  # type: ignore[method-assign]

    orchestrator = AgentOrchestrator(stub_service)
    execution = await orchestrator.execute_chat(
        ChatRequest(plan_id="plan_cas", message="fee cliff?")
    )
    assert execution.response.recommendation == "HOLD_UNTIL_CLIFF"
    assert "596.93" not in execution.response.text
    assert all(ev.tool != "fee_cliff" for ev in execution.response.evidence)
