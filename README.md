# TripGuard · 行程防崩盾

> **面向跨交通工具联程的连锁延误传播仿真、阶梯退改费率悬崖最优止损与实时改签护航 Agent 系统**  
> *An Agentic Multi-Modal Intercity Cascade-Delay Simulator, Tiered Fee-Cliff Optimal-Stopping Engine, and Zero-Hallucination Transit Copilot*

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-009688?logo=fastapi&logoColor=white)
![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25%20stdio-111827)
![Offline SPA](https://img.shields.io/badge/Frontend-Zero--Build%20Offline%20SPA-F59E0B)
![Tests](https://img.shields.io/badge/Tests-88%20Passed%20%7C%200%20Ruff%20Errors-10B981)

---

## 一、为什么普通导航解决不了“联程崩盘”？

春运回家、跨城面试或出差赶机，最令人崩溃的从来不是单段晚点 10 分钟，而是**多米诺骨牌式的连锁失接与费率悬崖**：

- 早上地铁临时限流 12 分钟，你可能就差 **1 分钟** 错过高铁检票或航班截载——这在现实中不是“多等 1 分钟”，而是直接**非连续跃迁**到 90~180 分钟后的下一班，甚至当日滞留；
- 一旦误了前段，后段高铁/航班作废、酒店超过 **18:00 免费取消截止点**，总损失瞬间从几十元飙升到上千元；
- 与此同时，**12306、航司、酒店的退改签费率是一条陡峭的阶梯悬崖**（48h / 24h / 2h / 30m / 发车后费率剧跳）：**太早恐慌改签**白花手续费和差价，**死扛太晚**又可能直接撞上误车和酒店全损；
- 更棘手的是**枢纽关联延误**（$\kappa$）：雷雨、大雾或春运枢纽爆满时，路面交通、高铁与航班往往同时恶化，按“各段独立”算出来的准点率会严重虚高。

高德、12306、航旅纵横各自只管自己那一段，而 **TripGuard（「行程防崩盾」）** 将**1 分钟粒度精确离散 PMF 班次传播 + 边缘保真贝叶斯枢纽关联模型 + 12306/航司/酒店整数分精度阶梯费率悬崖 Bellman 最优停止 + RFC 6901 零幻觉证据链 Agent & MCP Server** 整合进一套 **100% 离线可运行、零 Node.js 构建依赖** 的完整系统。

---

## 二、四大核心体验与交互控制室

### 1. 联程防崩驾驶舱（Cascade Risk Control Room）
- **精确拍板止损钟点（Decision Cliff Hero）**：直接算出当前究竟该 **继续等待至精确时刻 $t^*$ 再改签（`HOLD_UNTIL_CLIFF`）**、**立即改签备选班次（`REBOOK_NOW`）**、**立即地铁切网约车接驳救援（`SWITCH_FEEDER`）**，还是**果断放弃行程保住酒店与退票残值（`ABORT_MIN_LOSS`）**，并透明拆解 9 项 `LossBreakdown` 精确到分（严格分离现金损失与效用损失）。
- **四套原生内联 SVG 专业图表（零 CDN）**：
  - **多米诺联程时间轴**：按当前推荐生效策略呈现连续段/离散班次段、硬截载线（`min(check_in_cutoff, boarding_close)`）、酒店免费取消线与各段赶上/失接概率；
  - **到达时间 PMF 分布图**：精确展示截止时间前后概率质量、独立假设基线叠加，以及显式 `STRANDED` / `ABORT` 质量守恒柱；
  - **阶梯退改费率与延迟止损曲线**：直观呈现 12306 / 航司 / 酒店费率跳变与强制延迟期望损失 $W(t)$，高亮精确决策悬崖 $t^*$；
  - **帕累托前沿散点图**：对比候选策略在「期望总损失（¥）」与「按时到达概率」上的非支配前沿。
- **实时异常注入与 $\kappa$ 枢纽联动**：一键模拟延迟报告、枢纽天气信号、当前位置推进与时钟演进，全程走双计数器 `(revision, state_seq)` 原子 CAS 乐观锁与 `event_id` 幂等重放。

### 2. RFC 6901 零幻觉护航 Agent 与 MCP `2025-11-25`
- **双模式零幻觉架构（不变量 D6）**：支持 OpenAI 兼容在线工具调用与 **100% 离线确定性中英文护航引擎**。在线模式仅允许模型在已校验的类型化声明集合内选择表达，最终数字、策略与商业状态免责声明由确定性校验层渲染；任何伪造“已退票成功/已改签”、自相矛盾建议或概率张冠李戴均被 fail-closed 拦截替换。
- **可点击 RFC 6901 证据胶囊（Evidence Pills）与 UTF-8 SSE**：Agent 输出的每一个金额、概率、时刻与止损悬崖均附带精确 JSON Pointer 绑定至单一不可变 `snapshot_id`，前端点击即可高亮核对对应数据卡片，并支持流式 `ToolTrace` 展开与陈旧计划自动重算。
- **标准 MCP `2025-11-25` `stdio` 服务**：内置 `tripguard-mcp` 入口，严格执行 `initialize -> notifications/initialized -> tools/list|call` 生命周期状态机，默认只读安全（`persist.default = false`），支持与 FastAPI 跨进程共享 SQLite WAL 状态。

---

## 三、系统架构与六大工程不变量（D1–D6）

```mermaid
flowchart TB
    UI["零构建控制室 ES6 SPA (frontend/)<br/>多米诺时间轴 · PMF · 费率悬崖 · 帕累托前沿 · 证据链副驾"]
    API["FastAPI 应用与生命周期管理 (main.py / api/router.py)<br/>localhost CORS · ThreadPoolExecutor · 统一错误信封"]
    AGENT["零幻觉护航 Agent (agent/orchestrator.py + grounding.py)<br/>RFC 6901 Evidence 校验 · UTF-8 SSE · 单快照锁定"]
    MCP["独立 MCP 2025-11-25 stdio 服务 (tripguard-mcp)<br/>严格状态机握手 · 7 个强类型工具"]
    SVC["TripGuardServiceProtocol（单一真源 · 无环依赖）"]

    ENG["纯 NumPy 数学引擎 (engine/)<br/>1-min PMF 传播 · 5 态贝叶斯枢纽 Z · 分单位阶梯费率<br/>Bellman 最优停止 DP · 增量剪枝帕累托前沿"]
    STORE["SQLite WAL / Memory 仓储 (storage/)<br/>冻结 DTO · 不可变 snapshot_id · 原子 CAS (rev, seq) · event_id 幂等"]

    UI --> API
    API --> SVC
    API --> AGENT
    AGENT --> SVC
    MCP --> SVC
    SVC --> ENG
    SVC --> STORE
```

| 编号 | 架构不变量 | 工程保证 |
| :---: | --- | --- |
| **D1** | **概率质量守恒与确定性** | 每一步连续/离散班次转移严格满足 $\lvert \sum_t p(t) + s - 1 \rvert < 10^{-12}$；超视野质量显式进入 `STRANDED`，绝不静默截断或重归一化；全部 DTO 禁用 `NaN`/`Inf`。 |
| **D2** | **时间因果性与精确截载/悬崖边界** | 内部统一为分钟对齐 UTC `AwareDatetime`（保留 IANA 展示时区）；检票/截载闭区间 `a <= c_j`，酒店免费取消开区间 `t < T_hotel`；拒绝早于发布时间的未来信号与过期班次改签。 |
| **D3** | **边缘保真的枢纽关联贝叶斯推断** | 5 档共享隐状态 $Z \in \{0,\dots,4\}$ 配合边缘保真耦合 $f_{\ell,k}^{(\kappa)}=(1-\kappa)\bar{R}_\ell+\kappa R_{\ell,k}$，$\kappa=0$ 严格退化为独立模型；同一物理观测仅更新一次后验。 |
| **D4** | **最优停止与整数分财务精确核算** | Bellman 逆向归纳最小化期望损失，12306/航司/酒店费率采用整数分（`Decimal`）精确边界，确保 `sum(LossBreakdown) == expected_loss_cny` 且包含未触发未来物理信号叠加。 |
| **D5** | **冻结 DTO、原子 CAS 与事件幂等** | 全部公共 DTO `frozen=True, extra="forbid"` + `StrictBool`；SQLite `BEGIN IMMEDIATE` 原子校验 `(plan_id, expected_revision, expected_state_seq)`（冲突返 `409 PLAN_CONFLICT`），同 `event_id` 幂等重放、负载冲突返 `409 DUPLICATE_EVENT`。 |
| **D6** | **零幻觉证据链与严格 MCP 协议** | Agent 每项数值均经 RFC 6901 指针绑定同一 `snapshot_id`；`tripguard-mcp` 严格拦截未握手调用、非法 `initialize`、`id: null` 与 `NaN` 帧。 |

> 完整数学推导、冻结 DTO 定义与测试不变量矩阵见：[docs/architecture.md](docs/architecture.md)、[docs/math_model.md](docs/math_model.md)、[docs/api_contract.md](docs/api_contract.md)。

---

## 四、可复现量化回测结果（Seed `20261231`，`N=20,000` 蒙特卡洛交叉验证）

所有实验均可通过一条命令比特级复现（明确标注为 `synthetic: true` 合成真值评估）：

```bash
python -m benchmarks.run_benchmarks --seed 20261231
```

### 1. 四大黄金现实场景精确结果（`max_mass_error = 4.44e-16`）

| 黄金场景 | 最优决策 | 决策悬崖 $t^*$ | 期望损失 (¥) | 准点率 | 核心对比收益 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Case A · 费率悬崖精准止损** | `HOLD_UNTIL_CLIFF` | `+89m (07:29)` | **¥159.17** | `88.56%` | 比死扛省 **¥67.88**，比恐慌改签省 **¥60.95** |
| **Case B · 枢纽风暴关联翻转** | `REBOOK_NOW` | `+14m` | **¥596.93** | `79.42%` | 重度风暴后验 `12% → 74.77%`，翻转 $\kappa=0$ 死扛策略省 **¥147.28** |
| **Case C · 地铁切网约车救援** | `SWITCH_FEEDER` | `+0m` | **¥173.24** | `92.66%` | ¥65 打车将准点率从 `21.94%` 拉升 **+70.72 pp**，省 **¥991.44** |
| **Case D · 不可挽回滞留止损** | `ABORT_MIN_LOSS` | `+9m` | **¥1,005.00** | `0%`（止损退出） | 及时退掉 ¥680 酒店 + ¥420 车票残值，比死扛省 **¥1,567.18** |

### 2. 400 组随机联程压力回测对比（`benchmarks/results/summary.json`）

| 模型 / 策略（400 组压力场景） | 平均期望损失 (¥) | 相对死扛节省 (¥) | 平均准点率 | 平均滞留率 | Brier Score ↓ | 校准误差 ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_linear_sum`（忽略班次截载跳变） | `¥349.80`* | — | `67.24%`* | `0.00%`* | `0.3229` | `0.2513` |
| `hold_forever`（一路死扛） | `¥1,048.07` | `¥0.00` | `42.11%` | `26.61%` | `0.1624` | `0.00020` |
| `panic_rebook_now`（恐慌立刻改签） | `¥1,027.61` | `+¥20.46` | — | — | — | — |
| `independent_kappa_0`（忽略枢纽关联） | `¥519.20` | `+¥528.87` | `51.61%` | — | `0.1932` | `0.0955` |
| **`fee_cliff_optimal_stopping`（TripGuard）** | **`¥498.25`** | **`+¥549.82` (-52.5%)** | **`62.25%`** | **`0.93%` (-96.5%)** | **`0.0907`** | **`0.00025`** |

> \* 注：`naive_linear_sum` 因忽略离散截载与滞留悬崖，呈现严重虚高的准点预测与虚假 `0%` 滞留估计（ECE 高达 `0.2513`）。TripGuard 在 **400/400** 场景中无一劣于最优静态基线，并在 **82/400** 场景中准确捕获枢纽相关性引发的策略翻转（蒙特卡洛最大准点/滞留误差 `0.0080 / 0.0086 < 0.015`）。

---

## 五、3 分钟本地运行（仅需 Python 3.11+，100% 离线）

前端采用**零构建模块化 ES6 SPA + 原生 SVG**，无需 Node.js / npm，也无需任何外部 API Key：

```bash
# 1. 创建虚拟环境并安装（推荐 uv，亦可用 python -m venv + pip）
uv venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. 启动全栈服务并访问 http://127.0.0.1:8000
uvicorn tripguard.main:app --reload --port 8000
# 或工厂模式：uvicorn tripguard.main:get_app --factory --port 8000

# 3. 运行全量测试、代码检查与可复现基准
pytest -v tests/
ruff check backend data benchmarks tests
python -m benchmarks.run_benchmarks --seed 20261231
```

---

## 六、在线 LLM 模式与 MCP (`2025-11-25`) 接入

### 1. 可选开启在线 OpenAI 兼容模式
未配置 Key 时自动运行本地离线确定性护航引擎；配置以下环境变量后自动启用在线工具调用（仍受 **D6** 类型化声明与 fail-closed 零幻觉校验保护）：

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"
export TRIPGUARD_AGENT_MODEL="gpt-4o-mini"
```

### 2. 作为标准 MCP Server 接入外部客户端（Codex / Claude / Antigravity）

```json
{
  "mcpServers": {
    "tripguard": {
      "command": "python",
      "args": ["-m", "tripguard.agent.mcp_server"]
    }
  }
}
```

暴露的 7 个强类型工具：`list_scenarios` · `get_scenario` · `evaluate_itinerary` · `compare_strategies` · `fee_cliff` · `report_disruption` · `replan`（所有写工具默认 `persist = false`，仅显式启用且提供合法 CAS 版本时落盘）。

---

## 七、诚实的工程边界与后续演进

- **当前定位与免责声明**：TripGuard 是**决策辅助与概率推演引擎**，**不执行真实的 12306/航司/酒店退改签交易**；基准评估基于 `synthetic: true` 合成真值生成器与典型示范费率表，旨在严谨验证概率传播、阶梯止损与零幻觉架构正确性。
- **下一步演进路线**：
  1. 接入真实航旅/铁路历史延误分位数分布与实时余票/票价 API 适配器；
  2. 扩展多旅客同行与联程行李直挂/非直挂的复合截载约束；
  3. 增加移动端 PWA 离线推送提醒，在逼近 `decision_cliff_at` 前主动触发重算预警。

---

## 协作开发说明

本项目在数学建模、数值交叉验证、全栈实现及对抗性代码审查全流程中采用多智能体协同工程模式（由 **GPT-6.3-Astra** 与多角色 Swarm 工程团队协同完成并经 88 项自动化与实机回归测试验证）。
