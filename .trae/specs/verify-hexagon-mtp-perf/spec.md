# Qwen3.5-0.8B MTP 解码支持验证 + 一致性 + 性能对比 Spec（任务 4/5/6）

## Why

任务 1–3 已完成：Hexagon 后端编译修复（int8 conv inf scale clamp）、Qwen3.5-0.8B 导出
MNN/C4 格式、Hexagon 推理与原始模型一致性验证（nosmooth C4 模型，CPU/Hexagon 译文正确、
`llm_logits_diff` argmax 1/64，结论见任务书
`.trae/documents/qwen35-0-8b-hexagon-build-export-verify.md`）。

剩余任务 4/5/6：
- **任务 4**：验证 Qwen3.5-0.8B 的 MTP 投机解码是否支持；不支持则给出能否支持、
  能否支持 Hexagon 后端推理的结论；
- **任务 5**：MTP 支持后，CPU/Hexagon 推理结果与原始模型一致性；
- **任务 6**：CPU vs Hexagon 推理性能对比。

背景约束（已验证事实）：
- 可用模型为 **C4 关 smooth** 导出 `/workspace/dbg/model_export_c4_quant_nosmooth/`
  （设备端 `/data/local/tmp/lx_ws/model_c4_nosmooth/`，`is_visual:false`）；C4+smooth 导出
  退化（独立 bug，不在本 spec 范围）；
- 导出产物已含 `mtp.mnn` + `mtp.mnn.weight`；引擎已内置 MTP：
  `transformers/llm/engine/src/speculative_decoding/mtp.cpp`，config 键
  `speculative_type: "mtp"`（`llmconfig.hpp` L639），`draft_predict_length` 默认 3；
- 设备访问：SSH 隧道 `export ADB_SERVER_SOCKET=tcp:localhost:15037`，设备 6204ae70。

## What Changes

- 不修改 `source/`、`transformers/llm/export/`（只读）；验证基于现有二进制与模型。
- 新增设备端 MTP 验证 config（`speculative_type: "mtp"`），CPU 与 Hexagon 各一份。
- 新增 HF 参考输出脚本（放 `/tmp`，不落工作区），用于任务 5 与原始模型对照。
- 产出 llm_bench 性能数据（CPU vs Hexagon × MTP 开/关）。
- 结论写入任务书「任务 4/5/6 验证结论」章节。
- 若 MTP 在 Hexagon 上遇不支持算子或数值问题：定位并记录根因；若属
  `source/backend/hexagon/**` 缺陷则提出修复方案（改前需用户授权写 `source/`）。

## Impact

- Affected specs: 无既有 spec；本 spec 为新增（`verify-hexagon-mtp-perf`）。
- Affected code: 仅验证配置与文档；潜在 `source/backend/hexagon/**`（仅在发现缺陷且获授权时）。
- Affected 设备: 8397（6204ae70）。

## ADDED Requirements

### Requirement: MTP 解码支持验证（任务 4）
系统 SHALL 验证 Qwen3.5-0.8B 的 MTP 投机解码：CPU 后端能否启用并正确加速；
Hexagon 后端能否支持（不支持时给出根因与可行性结论）。

#### Scenario: CPU + MTP
- **WHEN** 设备 CPU config 加 `speculative_type: "mtp"`（`draft_predict_length: 3`）运行 llm_demo
- **THEN** 无报错，输出与关闭 MTP 的 greedy 结果一致（投机解码无损），
  llm_bench 记录 MTP 开/关 decode tok/s 与加速比

#### Scenario: Hexagon + MTP
- **WHEN** 设备 Hexagon config 加 `speculative_type: "mtp"` 运行
- **THEN** 得出明确结论之一并附日志证据：(a) 正常工作且输出一致；
  (b) 不支持 → 记录 `create unsupported`/崩溃/错误码并定位根因，给出"能否支持、
  如何支持"的结论（涉及 `source/` 修改先征得授权）；(c) 引擎/导出限制 → 记录限制点

### Requirement: MTP 后端一致性验证（任务 5）
系统 SHALL 在 MTP 支持的后端上，验证 MTP 开启时推理结果与原始模型（HF）及
MTP 关闭时一致。

#### Scenario: MTP 无损性
- **WHEN** 两后端（MTP 可用者）以 MTP 开/关分别 greedy 运行同一组 prompt（≥2 个）
- **THEN** MTP 开与关输出一致；与 HF 原始模型 greedy 输出语义一致（首 token 一致或语义等价）

### Requirement: 性能对比（任务 6）
系统 SHALL 产出 Qwen3.5-0.8B 在 CPU 与 Hexagon 后端的推理性能对比。

#### Scenario: 基准与 MTP 加速对比
- **WHEN** 运行 `llm_bench -a cpu/hexagon`（MTP 关/开，prefill 128 / decode 32，rep ≥1）
- **THEN** 记录 4 组 prefill/decode tok/s（MTP 不可用的后端记 MTP 关），
  Hexagon 明显快于 CPU 证明未整体回退；对比表写入任务书

## MODIFIED Requirements

（无）

## REMOVED Requirements

（无）