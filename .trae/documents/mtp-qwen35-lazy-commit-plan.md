# Qwen3.5-0.8B MTP 投机解码支持计划（CPU + Hexagon，方案 A 惰性提交语义）

## Summary

完成 prompt.md 中剩余任务：让 Qwen3.5-0.8B（混合 GatedDeltaNet LinearAttention 架构）在 MNN 上支持 MTP 投机解码（任务 4/5/6），验证 MTP 下 CPU/Hexagon 输出与原始（AR）模型一致（任务 5-重复），对比 MTP 前后 CPU/Hexagon 性能（任务 6-重复），代码直接更新在 workspace/project/AIInfer/MNN（任务 7，用户已授权直接改仓库文件）。

已完成、不在本计划范围：Hexagon 后端编译（任务 1）、C4 no-smooth 导出（任务 2）、AR 路径一致性（任务 3）、AR 性能基线（任务 6-重复）。

## Current State Analysis（关键事实，均已实证）

1. **MTP segfault 根因**：`transformers/llm/engine/src/speculative_decoding/mtp.cpp`
   - 首 draft（:144-150）：prefill 后 mtpForward 用 `logitsLastIdx` → 输出只有 1 个 logits 位置，但循环按 `mDraftLength` 次采样 → 越界；
   - prefill 后 `current_token == -1` 未采样，首条 draft 无锚点；
   - 循环内 draft 采样（:218-221）按 `(i*dim[1]+i_dft-1)*sample_size` 取址，dim[1] 小于预期时越界。
   - `/workspace/dbg/mtp_patched/mtp.cpp` 已有 3 个守卫（首 token 补采样 / num_logits clamp / 越界 break），设备实测崩溃消除。
2. **LA 状态回滚阻塞**：draft 被拒后 mtp.cpp:225 设 `mLlm->mMeta->remove = drafts.size() - i_dft`，下次 forward 时 LA 算子需部分擦除历史；但
   - `source/backend/cpu/CPULinearAttention.cpp:512-518`、`source/backend/hexagon/execution/HexagonLinearAttention.cpp:236-240` 对 `remove>0 && previous!=remove` 返回 NOT_SUPPORT → 生成中止。
   - LA 递归状态折叠全部历史，无法部分擦除；Metal 后端用 spec_block + pending 惰性提交（`source/backend/metal/MetalLinearAttention.mm:593-624、931-1033`）+ DFlash（`dflash.cpp:328-330、403`）验证了该语义。
3. **KVMeta 时序**：`mMeta->sync()` 在 forwardRaw 末尾（llm.cpp:708）执行，LA onExecute 执行期间 `remove/add/previous` 均为本轮有效值 → LA 算子可据此做回滚。`spec_block` 字段已存在（KVMeta.hpp:39），tuning forward 已支持（llm.cpp:537-541，受 `marksSpecBlock()` 控制）。
4. **状态可达性**：
   - CPU：`StateCache`（CPULinearAttention.hpp:24-32）持 conv/recurrent 状态 shared_ptr，prefill/decode clone 共享，host 直接可读写；
   - Hexagon：`HexagonLinearAttention::State` 持 convState/rnnState STATIC tensor，`HexagonBackend::getPtr` 返回 host 镜像指针（HexagonBackend.cpp:942-946），配合 `markHostInput/markHexagonOutput/flushCommand`（copyBuffer 模式，HexagonBackend.cpp:868-886）可安全做 host 侧快照；
   - MTP 模块（mtp.mnn）本身是纯 full-attention（导出无 LinearAttention），其 `mMtpMeta->remove` 回滚天然可行，无需改动。
5. **DSP skel 源码在仓库内**（`source/backend/hexagon/htp-ops-lib/src/dsp/linear_attention_ops.cc`），但本计划**不改 skel**（见方案决策）。
6. 设备模型：`/data/local/tmp/lx_ws/model_c4_nosmooth/`（含 cfg_mtp_* 配置）；Android 构建树 `/workspace/project/AIInfer/MNN/build`（NDK r26c）；PC x86 构建树 `/workspace/dbg/build_mtp`。
7. 权限：source/、transformers/ 属主 9005645，当前用户 leixian 只读——**用户已授权直接修改仓库文件**（执行时若遇 EACCES 需用户配合提权，见风险）。

## Proposed Changes：统一回滚机制「快照 + 截断重跑」

**方案 A（用户已选）的落地形态**：verify 块照常计算输出并提交状态（输出本就正确），但 LA 算子在 spec verify 执行前对 conv/recurrent 状态做快照、并缓存该块输入；下一轮执行时若 `mMeta->remove > 0`（有拒绝），则恢复快照、用缓存输入以 `seqLen = accepted` 截断重跑该算子，得到"快照 ⊕ 接受前缀"的正确状态。

选择理由（对比 Metal 式 pending 缓冲方案）：
- 语义与惰性提交完全等价（拒绝 token 永不污染后续状态），但**不需要新内核**——直接复用现有 gated_delta_rule/short_conv 核（delta rule 与因果 conv 均无前向依赖，前缀重跑与 AR 逐 token 结果逐位一致）；
- 额外代价仅为"每轮拒绝多一次 L=accepted 的算子重跑"，verify 块很小（mDraftLength+1 ≤ 数个 token），可忽略；
- CPU/Hexagon 同一套 host 侧逻辑，Hexagon 无需改 DSP skel、无需重编 skel 库。
- 若实测发现重跑路径有数值/正确性问题，回退方案是 Metal 式 pending 缓冲改造（CPU 需拆核，Hexagon 需改 skel）——本计划不默认采用。

### 改动 1：mtp.cpp 三守卫移植（修 segfault）

文件：`transformers/llm/engine/src/speculative_decoding/mtp.cpp`
- 以 `/workspace/dbg/mtp_patched/mtp.cpp` 为参照，先 `diff` 出 3 个守卫改动再合入仓库版：
  1. generate() 开头：`mContext->current_token == -1` 时用 `mLlm->sample(param.outputs[0], param.validLogitStart, param.validLogitSize)` 采出首 token；
  2. 首 draft 采样循环：`num_logits = mtpDraft[0]->getInfo()->dim[dim.size()-2]`，循环条件 `i < mDraftLength && i < num_logits`，不足位置保持 draft=0（由 draftVerify 拒绝）；
  3. 循环内 draft 采样：缓存 `dim1`，`sample_offset + sample_size` 越界则 break。

### 改动 2：MtpGeneration 接入 spec_block

文件：`transformers/llm/engine/src/speculative_decoding/generate.hpp`（MtpGeneration 声明 :75-89）、`mtp.cpp`
- MtpGeneration 覆写 `marksSpecBlock()` 返回 true（参照 DFlash，generate.hpp:134-136），使 llm.cpp:526-541 的 tuning forward 与真实 verify 一致；
- mtp.cpp generate() 循环内（:192 `forwardVec(drafts)` 前后）：
  ```cpp
  mLlm->mMeta->spec_block = drafts.size();
  auto outputs = mLlm->forwardVec(drafts);
  mLlm->mMeta->spec_block = 0;
  ```
- :225 `mLlm->mMeta->remove = drafts.size() - i_dft` 保持不变（即回滚信号）。

### 改动 3：CPULinearAttention 快照/回滚

文件：`source/backend/cpu/CPULinearAttention.hpp`、`source/backend/cpu/CPULinearAttention.cpp`
- `StateCache` 增加（随 clone 共享）：
  - `std::shared_ptr<Tensor> mSnapConv / mSnapRnn`：verify 前状态快照；
  - `std::shared_ptr<Tensor> mSnapQkv / mSnapA / mSnapB / mSnapConvW`：verify 块输入缓存（容量按首个 spec 块 seqLen 分配，更大则重分配）；
  - `size_t mSnapBlockLen = 0`：0 = 无有效快照。
- `onExecute`（:507 起）：
  - **替换 :512-518 的 NOT_SUPPORT 分支**为三态判断：
    - `remove > 0 && mSnapBlockLen > 0`（spec 回滚）：memcpy 快照回 mConvState/mRecurrentState；构造截断输入视图（维度第 3 维 = `accepted = mSnapBlockLen - remove`），复用现有 `gated_delta_rule_mnn`/`short_conv`（含 gateFold 路径：缓存的是折叠前 raw a/b，重跑时重新 applyGateFold）以 accepted 长度重跑，输出写入丢弃 buffer；清 `mSnapBlockLen = 0`；
    - `remove > 0 && previous != remove` 且无快照：维持 NOT_SUPPORT（普通部分擦除仍不支持，走 replayKeptHistory 的既有逻辑不变）；
    - 其余不变（全量重置逻辑 :520-528 保留，同时清 `mSnapBlockLen = 0`）。
  - **spec 快照采集**：`mMeta->spec_block > 0 && seqLen == mMeta->spec_block` 时，在执行核之前 memcpy 当前 conv/recurrent 状态到快照、缓存 inputs[0..3] 到输入缓存，置 `mSnapBlockLen = seqLen`；
  - 快照/缓存分配用 `Backend::STATIC`（与现有状态一致），onClone 共享。
- 注意：`resetHistory`（previous==remove）判定在回滚分支之后不再冲突——spec 回滚时 previous≠remove。

### 改动 4：HexagonLinearAttention 快照/回滚（host 侧，不改 skel）

文件：`source/backend/hexagon/execution/HexagonLinearAttention.hpp`、`.cpp`
- `State` 增加：host 侧快照 `std::vector<float> mSnapConv/mSnapRnn`、STATIC hexagon tensor 输入缓存 `mSnapQkv/mSnapA/mSnapB/mSnapConvW`、`mSnapBlockLen`；
- `onExecute`（:230 起）：
  - **替换 :236-240 NOT_SUPPORT 分支**，三态逻辑同 CPU；
  - **spec 快照**（`spec_block > 0`）：
    1. 读状态前按 copyBuffer 模式做缓存一致性处理（`flushCommand` + 对 convState/rnnState `markHexagonOutput`，参照 HexagonBackend.cpp:868-886），再 host memcpy 快照；
    2. 输入缓存：对 inputs[0..3] 同样 flush/mark 后 host 读入持久 tensor，写回后 `markHostInput`；
  - **回滚执行**：恢复快照到 convState/rnnState（写后 `markHostInput`）；构建一条 replay `HexagonCommand`：复用 `DSP_OP_LINEAR_ATTN`，`DSPLinearAttnParam` 拷贝自 mParam 但 `seqLen = accepted`，inputFds 指向输入缓存 + 原 convW/gateConst，outputFds 指向专用 dummy STATIC tensor（避免污染当前块输出），workspace 复用/按需分配；`cmd.execute()`；
  - 前置校验：skel 以 `p->seqLen` 驱动循环（linear_attention_ops.cc:1613 等已证实），截断重跑合法；`accepted ≤ mSnapBlockLen` 恒成立。
- 风险点（实现时验证）：Hexagon 命令批处理时序下 host 读 DSP 刚写数据的 flush/mark 细节——以设备上 `HexagonLinearAttention` + MTP 实测为准；若个别 buffer 无法安全 host 读，则对该 buffer 增加一条 DSP_OP_ZERO/COPY 类命令兜底（仍不改计算核）。

### 改动 5：验证与交付

- **prompt.md 更新**：把任务 4/5/6 的"验证结果"章节更新为 MTP 支持后的最终结论（支持状态、一致性数据、MTP 加速比、接受率）。
- 代码即改即交付于仓库（任务 7），不另存补丁；git 不主动 commit（按仓库规范留待用户）。

## 构建与部署

1. **PC x86 快迭代**（CPU 路径）：`/workspace/dbg/build_mtp`（或新建）`cmake -DMNN_BUILD_LLM=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON`，先验证 MTP 逻辑与一致性，再上设备。
2. **Android arm64**：复用 `/workspace/project/AIInfer/MNN/build`（NDK r26c，`-DMNN_BUILD_LLM=ON -DMNN_HEXAGON=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON`），全量 `make MNN -j` + llm_demo/llm_bench；部署 `libMNN.so`、`llm_demo`、`llm_bench` 到 8397（adb 隧道流程见 prompt.md / 项目记忆）。
3. 设备模型沿用 `/data/local/tmp/lx_ws/model_c4_nosmooth/`（cfg_mtp_* 配置；若 MTP 配置缺失则按 llmexport 产物补 config：`mtp_model` 指向 mtp.mnn、`draft_predict_length`）。

## Verification Steps

1. **单元级（可选，PC）**：`test/op/LinearAttentionTest.cpp` 现有 Metal-only spec 用例（:2681-2689，NaiveSpecVerify :2707 为语义参考）——扩展 CPU 用例：spec_block verify → 部分 remove → 截断重跑后，LA 输出与逐 token AR 参考一致（run_test.out）。
2. **CPU MTP 一致性**：同一 prompt（复用任务 3 的英文/中文 prompt），greedy：MTP 输出必须与 AR（非 MTP）输出**逐 token 完全一致**（投机解码无损性要求，不是语义级）。
3. **Hexagon MTP 一致性**：设备同 prompt，Hexagon MTP 输出 vs CPU AR 输出逐 token 对比；另跑 Hexagon AR 作参照。
4. **性能对比**（llm_demo/llm_bench，greedy，Low 精度）：
   - CPU：AR tg vs MTP tg（记录 accept rate，DUMP_PROFILE_INFO 统计）；
   - Hexagon：AR tg（基线 85.2 tok/s）vs MTP tg；
   - 报告 MTP 加速比；若 accept rate 过低导致无加速，如实记录结论。
5. **回归**：AR 路径（非 MTP）CPU/Hexagon 输出与任务 3 基线一致（确认 LA 改动不破坏普通推理）；llm_bench pp512/tg128 回归。

## Assumptions & Decisions

- 用户已确认：方案 A（惰性提交语义）；直接修改仓库文件（source/、transformers/ 只读属主问题由用户授权解决；若执行中仍 EACCES，暂停并请用户提权，不绕行）。
- 回滚机制采用"快照 + 截断重跑"（方案 A 的最低风险实现），不做 Metal 式 pending 缓冲内核改造；skel 不重编。
- MTP 首 draft 只有 1 个有效 token（MTP 头单层、prefill 只出 last-position logits），守卫 2 的 clamp 行为保留；后续轮次 all-logits 可出满 mDraftLength 个 draft。
- 不改导出（mtp.mnn 已满足）；不实现 Eagle/Lookahead 对 LA 的支持（超范围）。
- prompt.md 由用户维护结论章节，本计划只更新验证结果部分。

## Risks & Fallbacks

1. **Hexagon host 读 DSP 状态的缓存一致性**（主要风险）：按 copyBuffer 的 flush/mark 模式实现并设备实测；失败兜底 → Hexagon MTP 标记为"引擎侧就绪、后端阻塞"，先交付 CPU MTP（与任务 4 既有结论体例一致）。
2. **重跑路径数值偏差**：前缀重跑与 AR 逐 token 理论上逐位一致；若 fp16 路径出现批处理/单步差异导致 argmax 翻转，以 CPU fp32 PC 验证逻辑正确性、设备 fp16 报告语义级一致（与任务 3 体例一致）。
3. **accept rate 低 → MTP 无加速甚至变慢**：如实测量报告，结论计入 prompt.md（支持性 ≠ 收益）。
4. **文件权限**：执行前 `touch` 测试可写性；不可写立即走用户授权，不在 /workspace/dbg 做平行副本（避免双源漂移）。