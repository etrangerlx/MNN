# Qwen3.5-0.8B Hexagon Decode 归因结论与混合精度评估

日期：2026-12-19　设备：8397（Snapdragon，Hexagon v81，adb 6204ae70）
模型：Qwen3.5-0.8B（qwen3_5，hidden=1024，24 层，hybrid 线性注意力 + 全注意力），q4（block 64）权重 399.9MB

## 1. 结论（TL;DR）

- **Hexagon decode 已接近权重 DDR 带宽物理极限**：每 token 读取 ~325MB q4 权重，GEMV 内核实测有效带宽 42–52GB/s，占 decode 时间 77%。内核本身已经过多轮实测精调，单内核层面无可兑现的提升空间。
- **降位宽（q3/q2）在 Hexagon 上当前不可行**：导出侧 `--quant_bit` 支持 2/3，但 2/3 bit 走 CPU ARMv8.2 i8mm 路径，Hexagon 后端只有 int4 vrmpy GEMV 内核，没有对应的 2/3 bit skel 内核——q3/q2 导出后 Hexagon 无法承接这些算子。
- **与 CPU 的差距（100.7 vs 114.8 tok/s，约 1.2ms/token）是结构性的**：Hexagon 每 token 固定承担 ~1ms 的 RPC/flush/sync 开销（CPU 无此项），加上线性注意力在 DSP 上用 HVX fp32 计算（1.11ms/token）。要反超需要架构级改动（跨 op 权重预取流水），不是内核调参能解决的。
- 建议：**接受当前 decode 表现为该模型的合理水平**；Hexagon 的价值在 prefill（2.5–10×）与内存占用（1/4.6）。若坚持追 decode，见 §5 的两个架构级选项。

## 2. 归因数据链

### 2.1 flush 相位计时（本轮插桩，skel 侧 profile 槽 250–255）

每次 decode step 的 cmd-flush RPC 平均 10.90ms（profile 构建），分解：

| 相位 | 时间 | 占比 |
|---|---|---|
| cmd_loop（核函数执行） | 9.69ms | 89% |
| sync_out（host↔DSP 输出同步） | ~0.56ms | 5% |
| host RPC 开销（doorbell 等） | ~0.46ms | 4% |
| sync_in | 0.12ms | 1% |
| MmapManager init + destroy | 0.07ms | <1% |

**MmapManager 每 flush 重建假设被否证**（此前头号嫌疑，实际仅 0.07ms），DSP 侧常驻优化无价值。

### 2.2 decode 每 token 时间构成（非 profile 构建，9.93ms/tok）

| 部分 | 时间 | 说明 |
|---|---|---|
| GEMV（op41/op47） | ~7.7ms | int8 激活 × int4 权重 vrmpy，读 ~325MB/tok |
| LINEAR_ATTN | ~1.11ms | 状态已常驻 worker VTCM，非 I/O 瓶颈 |
| 其他小 op | ~0.7ms | norm/elementwise/attention 等 |
| sync + RPC | ~1ms | 见上表，CPU 后端无此项 |

### 2.3 GEMV 带宽核算

- 权重流量：0.8B 参数 q4 ≈ 325MB/token（全量权重每 token 读一遍，无复用可能）。
- 实测：325MB / 7.7ms ≈ **42–52GB/s**，与 HTP ordered DMA 链（src_bypass 流式）的可达带宽一致。
- 内核供数路径唯一：DDR →(DMA)→ VTCM →(HVX vrmpy)→ 输出；unpack/量化等计算均已与 DMA 重叠（代码注释含逐项实测记录）。

## 3. GEMV 内核已应用的优化（无重复空间）

`source/backend/hexagon/htp-ops-lib/src/dsp/ops/matmul_q4block_gemv_i8.c`：

1. 全整数域计算：激活 per-token 对称 int8 量化，权重 int4 [-8,7]，`Q6_Vw_vrmpyacc` 点积，每 block 一次 fp32 反量化——绕开 HMX（M=1 时 64 行 tile 浪费 98%）与 fp16 dequant。
2. 单条 ordered DMA 链（scales → 权重分 chunk），worker 按 descriptor done-bit 门控，计算与权重流重叠。
3. lm_head 双 buffer chunk 路径：chunk c+1 的 DMA 与 chunk c 的计算并行。
4. vdelta 网络广播激活 splat（替代标量 load+splat，曾因 VTCM 回读停顿 ~36ns/group）。
5. vror 树横向归约（替代 HVX store→标量 load，后者每次 GEMV ~1µs）。
6. 非对称量化 qbias 与 scale 同 entry 布局，一次 DMA 覆盖；块激活和预 splat 一次、全 oc-tile 复用。

结论：剩余可改进点只有 **inter-op 间隙**（24+ 次 GEMV 调用各自的 DMA 启动/drain 尾巴，估计合计 ~1ms 量级，未实测），消除它需要跨 op 的权重预取流水——见 §5。

### 3.1 int4 vrmpy GEMV vs 旧 HMX int4 路径：设备实测 A/B（2026-12-20）

对照实验：host 侧 `MNN_HEXAGON_GEMV_I8=0` 强制回退旧路径（reorderInt4WeightForHmx + HMX fp16 反量化），skel 不变；同一 libMNN.so、同机同 prompt，llm_bench `-a hexagon -p 64 -n 128`，交替 2 轮（tg128 = 纯 decode，1-token 上下文）：

| 路径 | tg128 round1 | tg128 round2 | pp64 |
|---|---|---|---|
| int4 vrmpy GEMV（新） | 84.34 | **85.58** | 1842 / 1834 |
| HMX int4 fp16 dequant（旧） | 48.48 | 48.52 | 1825 / 1812 |

- **decode 增益 ≈ 1.76×（+76%）**，与 §3 的带宽推算（~1.7–2×）吻合；prefill 差异在噪声内（M=1 内核不影响 prefill 路径）。
- 正确性：count_to_ten greedy 输出两条路径逐字一致。
- 注：本构建带 host 侧 flush 相位插桩（绝对值对应 profile 构建档位），A/B 比值不受影响。
- LinearAttention 无此对照条件（无 DSP LA 则模型无法在 Hexagon 端到端运行），其贡献体现为可行性 + prefill 加速，不计入本 A/B。

## 4. 混合精度 / 降位宽评估

### 4.1 导出侧能力（transformers/llm/export）

- `--quant_bit`：2/3/4/8/16。注释明确 **2 和 3 需要 ARMv8.2 i8mm + FP16**（即 CPU 路径）；`--lm_quant_bit`（lm_head 单独位宽）仅 4/8/16。
- 校准方法：AWQ / SmoothQuant / HQQ / OmniQuant / QAT（QAT 支持 2/3/4/8 bit，含 lm_head 独立位宽）。
- `--scale_bit`：scale/zero-point 存储 fp16（默认）或 fp32；8/4 bit "reserved for future"，未实现。
- embedding：bf16 独立文件（tie 时），decode 时是 gather 读，非带宽瓶颈，无优化价值。

### 4.2 关键限制：Hexagon 没有 q2/q3 内核

Hexagon GEMV 执行链（host reorder `reorderInt4WeightForVrmpyGemv` → skel int4 布局契约 → vrmpy 内核）以 4 bit 为前提：

- vrmpy 指令天然消费 4-bit Nibble 展开后的 int8 对；2/3 bit 需要 bit-stream 解包（vdebbitexpand / 查表），是全新内核 + 全新 host 侧布局。
- 当前若导出 q3 模型，相关 Linear 在 Hexagon 上无匹配 Execution，回落 CPU 或转换失败——decode 变成 CPU/DSP 混合，反而更慢。

### 4.3 收益测算（假设未来补齐 q3 内核）

| 位宽 | 权重流量 | GEMV 估算 | decode 估算 | 对比 CPU 8.71ms |
|---|---|---|---|---|
| q4（现状） | ~325MB | 7.7ms | 9.93ms | 慢 ~14% |
| q3 | ~244MB | ~5.8ms | ~8.0ms | **快 ~8%** |
| q2 | ~163MB | ~3.9ms | ~6.1ms | 快 ~30% |

精度风险：0.8B 小模型对低 bit 敏感；q3 + AWQ/HQQ + block 64 或许可控，q2 在如此小模型上退化风险高。需要完整评测集（含中文/数学/多图用例）验证，且 **CPU 端同样受益**（i8mm 路径已支持），不是 Hexagon 专属收益。

### 4.4 已否证的精度方向（勿重试）

- HMX fp16 decode（M=1 tile 浪费）；GEMV 拆累加器；LA 状态 fp16 化（VTCM 常驻、非 I/O 瓶颈，预计无效）；KV 每 token host↔DSP 搬运；GEMV int 路由；MTP 投机解码（LA 状态不支持部分回滚，实测不可用）。

## 5. 剩余架构级选项（如坚持追 decode）

1. **跨 op 权重预取流水**：在 decode step 内以下一层的权重 DMA 预取覆盖当前层计算尾部，消去 ~24 次调用的启动/drain 间隙。改动范围：HexagonBackend 调度 + skel 命令接口；收益上限 ~1ms/token（恰好是追平 CPU 的量级），不确定性高（间隙占比未实测）。
2. **LINEAR_ATTN decode fp16 化**：内部 fp32 状态计算改 fp16 向量域，指令数减半，预计省 ~0.5ms；风险是递归状态长上下文精度退化，需生成质量全验证。
3. 两者叠加理论上可反超 CPU ~10%，但都属于中大型改动 + 高验证成本。

## 6. 建议

- **短期**：维持 q4 + 现状内核；decode 差距记录为已知限制。Hexagon 定位保持 prefill/内存优势场景。
- **中期（若低 bit 有产品需求）**：走 q3 + AWQ/HQQ 导出，先在 CPU（i8mm）验证精度与收益；Hexagon 侧 q3 内核作为独立 feature 立项（新 skel 布局 + vrmpy 替代解包内核）。
- 本轮归因资产：skel 侧 flush 相位插桩（execute_command.cc 槽 250–255 + dsp_op_name.h + HexagonRuntime 汇总打印）、SWIV 签名流程（sign.py）、设备 profile 工作流，均可复用于后续 perf 分析。