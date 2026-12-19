# Tasks

- [x] Task 1: MTP 验证准备
  - [x] SubTask 1.1: 确认设备 `model_c4_nosmooth/` 模型与非 MTP 基线输出可用
        （CPU/Hexagon llm_demo 各跑通一次）
  - [x] SubTask 1.2: 创建 `cfg_mtp_cpu.json` / `cfg_mtp_hex.json`
        （`speculative_type:"mtp"`, `draft_predict_length:3`，其余同 cfg_cpu/cfg_hex）
  - [x] SubTask 1.3: 在 env_MNN 生成 HF 参考输出（≥2 prompt，greedy ≤64 token，
        `apply_chat_template(add_generation_prompt=True)`，存 `/tmp/hf_ref.json`）

- [ ] Task 2: MTP 支持验证 — CPU（任务 4 前半）
  - [ ] SubTask 2.1: llm_demo 跑 `cfg_mtp_cpu.json`，确认无报错、输出与非 MTP greedy 一致
  - [ ] SubTask 2.2: llm_bench 对比 MTP 开/关 decode tok/s，记录加速比（含接受率若有日志）

- [ ] Task 3: MTP 支持验证 — Hexagon（任务 4 后半）
  - [ ] SubTask 3.1: llm_demo 跑 `cfg_mtp_hex.json`，捕获完整日志
  - [ ] SubTask 3.2: 若失败：提取 `create unsupported`/tombstone/错误码，定位根因
        （hexagon 后端 vs mtp.cpp vs 导出图），给出"能否支持、如何支持"结论
        （涉及 `source/` 修改先征得用户授权）
  - [ ] SubTask 3.3: 若成功：llm_bench 记录 Hexagon MTP 开/关 tok/s

- [ ] Task 4: MTP 一致性验证（任务 5）
  - [ ] SubTask 4.1: MTP 可用的后端上，MTP 开/关同 prompt 输出一致性核对
  - [ ] SubTask 4.2: 与 HF 参考对照（首 token / 语义等价）

- [ ] Task 5: 性能对比与汇总（任务 6）
  - [ ] SubTask 5.1: 汇总性能表（CPU/Hexagon × MTP 开关，prefill/decode tok/s）
  - [ ] SubTask 5.2: 任务书新增「任务 4/5/6 验证结论」章节；清理设备残留进程与 tombstone 检查

# Task Dependencies

- Task 2、Task 3 依赖 Task 1（可先 CPU 后 Hexagon 串行，因 Hexagon 结论可能受 CPU 结果影响）
- Task 4 依赖 Task 2/3（仅对 MTP 可用的后端做一致性）
- Task 5 依赖 Task 2/3/4