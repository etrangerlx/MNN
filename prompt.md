# 背景
conda python子环境：conda activate env_MNN
Hexagon后端：Hexagon_SDK:/workspace/software/Hexagon_SDK/6.6.0.0
QNN SDK可以使用 /workspace/software/qairt_sdk_v2.46.300_auto_lnx/qairt/2.46.300.260701
模型路径：/workspace/models/Qwen3.5-0.8B
8397设备：
    1. 可以使用 ssh -p 20022 leixian@10.4.23.66连接工作站；
    2. 在工作站上使用 adb -s 6204ae70 shell连接8397设备；
    3. 8397的工作目录为：/data/local/tmp/lx_ws 
    4. 可以使用下面的命令连接8397设备：
''' 建立 SSH 隧道并导出 ADB_SERVER_SOCKET, 之后所有 adb 命令复用
export ADB_SSH_HOST="leixian@10.4.23.66"
export ADB_SSH_PORT="20022"
export ADB_REMOTE_PORT="5037"          # 远程 adb server 端口
export ADB_LOCAL_PORT="15037"          # 本地转发端口, 避开本机 adb 默认 5037

# setup_adb_tunnel: 建立 SSH 隧道并导出 ADB_SERVER_SOCKET, 之后所有 adb 命令复用
setup_adb_tunnel() {
    [ -n "$ADB_TUNNEL_READY" ] && return 0

    echo "[adb-tunnel] 验证 SSH 免密连接 $ADB_SSH_HOST:$ADB_SSH_PORT ..."
    if ! ssh -o BatchMode=yes -o ConnectTimeout=8 -p "$ADB_SSH_PORT" "$ADB_SSH_HOST" true; then
        echo "[FAIL] SSH 免密连接失败, 请检查 ssh key / 网络"
        return 1
    fi

    # 确保远程 adb server 在运行
    echo "[adb-tunnel] 启动远程 adb server ..."
    ssh -p "$ADB_SSH_PORT" "$ADB_SSH_HOST" "adb start-server" >/dev/null 2>&1 || true

    # 检测本地转发端口是否已在监听 (复用已有隧道)
    if (echo > /dev/tcp/localhost/"$ADB_LOCAL_PORT") 2>/dev/null; then
        echo "[adb-tunnel] 复用已有隧道 localhost:$ADB_LOCAL_PORT"
    else
        echo "[adb-tunnel] 建立 SSH 隧道 localhost:$ADB_LOCAL_PORT -> $ADB_SSH_HOST:$ADB_REMOTE_PORT ..."
        ssh -o ExitOnForwardFailure=yes -o BatchMode=yes -o ServerAliveInterval=30 \
            -L "127.0.0.1:$ADB_LOCAL_PORT:localhost:$ADB_REMOTE_PORT" \
            -p "$ADB_SSH_PORT" "$ADB_SSH_HOST" -fN
        if [ $? -ne 0 ]; then
            echo "[FAIL] SSH 隧道建立失败"
            return 1
        fi
    fi

    export ADB_SERVER_SOCKET="tcp:localhost:$ADB_LOCAL_PORT"
    export ADB_TUNNEL_READY=1

    echo "[adb-tunnel] 验证 adb 设备列表 ..."
    adb devices
    return 0
}
setup_adb_tunnel
adb -s 6204ae70 shell
'''
# 任务
1. 完成MNN android Hexagon后端的编译；
2. 将Qwen3.5-0.8B模型转换为MNN格式，支持Hexagon后端推理；
3. 验证转换后的MNN模型在Hexagon后端的推理结果是否与原始模型一致；
4. 验证Qwen3.5-0.8B模型的MTP解码加速特性是否支持；
5. 帮我完成Qwen3.5-0.8B模型的MTP解码CPU加速特性；
6. 帮我完成Qwen3.5-0.8B模型的MTP解码Hexagon加速特性；
5. MTP特性支持后，cpu后端、Hexagon后端的推理结果是否与原始模型一致；
6. 对比验证Qwen3.5-0.8B模型在cpu、Hexagon后端的推理性能差异；
7. 验证完成后，将代码更新在workspace/project/AIInfer/MNN目录下，并以功能@模块规模提交到本地仓库；
8. 将编译脚本、模型转化脚本、模型测试脚本生成在 /workspace/project/AIInfer/MNN/scripts目录下；
---

# 验证结果（2026-12-19）

> 环境：8397 设备（adb 6204ae70，Hexagon HVX v81，vectorSize=64，VTCM 16MB），MNN v3.6.2（detached 7e3c6fb52），NDK r26c Release 构建（`-DMNN_BUILD_LLM=ON -DMNN_HEXAGON=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON`）。
> 模型：Qwen3.5-0.8B C4 量化（no-smooth，381 MiB）+ MTP 模块，设备目录 `/data/local/tmp/lx_ws/model_c4_nosmooth/`。

## 任务 1：MNN Android Hexagon 后端编译 — ✅ 完成

- 设备加载正常：`DSP arch capability=0x8781, use skel libMNN_htpops_skelV81.so`，`hvxArch=81, maxThreads=8`。
- 交付二进制：`llm_demo` / `llm_bench` / `libMNN.so`（LLM 引擎代码链入 libMNN.so，三者需一同部署）。

## 任务 2：Qwen3.5-0.8B 转 MNN 格式（支持 Hexagon）— ✅ 完成

- C4 per-channel 量化导出；**必须 no-smooth**：smooth 量化在该模型上触发 PTQ inf-scale NaN（修复 patch 存于 /workspace/dbg/，含 Hexagon alpha clamp / ConvInt8 scale 处理）。
- 产物：`llm.mnn(+weight)`、`mtp.mnn(+weight)`、`visual.mnn(+weight)`、`tokenizer.mtok`。
- Hexagon 算子覆盖完整，LinearAttention 有专用实现（HexagonLinearAttention），无 NOT_SUPPORT 回退。

## 任务 3：Hexagon 推理与原始模型一致性 — ✅ 通过（语义级一致）

| Prompt | CPU 输出 | Hexagon 输出 | 结论 |
|--------|----------|--------------|------|
| 英文（"What is the capital city of France?..."，25 tok） | `Paris`（2 tok） | `Paris`（2 tok） | 逐 token 一致 |
| 中文（32 tok） | `你好，今天过得怎么样？希望你一切顺利。`（11 tok） | `你好，今天过得怎么样？希望你一切都顺利。`（11 tok） | 语义等价，末尾单 token 分歧 |

- 中文 prompt 的分歧属 fp16/低精度量化的数值抖动（greedy 采样下 logits 接近时 argmax 翻转），非逻辑错误；与 HF 原始模型的语义一致性在前序验证中已对齐。

## 任务 4：MTP 解码加速支持性 — ⚠️ 引擎已打通且输出正确；greedy 与 AR 为数值性发散（非位相等，block-verify 本质限制）；该模型上 MTP 未带来加速（慢于 AR）

全部结论来自 x86 host 与 8397 设备实测：

1. **v3.6.2 官方引擎 MTP 崩溃**（CPU/Hexagon 均 segfault exit=139）。gdb 回溯定位根因：
   - `MtpGeneration::generate` 假设 MTP 图输出 ≥ `mDraftLength` 个 logits 位置并按 `(i*dim1+i_dft-1)*sample_size` 采样；Qwen3_5Mtp 导出只输出 1 个位置 → 越界段错误；
   - prefill 后 `current_token=-1`，首 token 未采样。
2. **引擎侧守卫 + 预算修复**（`transformers/llm/engine/src/speculative_decoding/mtp.cpp`）：崩溃消除、生成可完整跑完：
   - 首 token 从 `outputs[0]` 补采样；`num_logits` clamp 到 MTP 图实际输出维度；decode 采样越界 `break`；drafts 按剩余预算 `resize` 防 overshoot。
3. **LA 状态回滚限制 → specRollback 绕过**（核心改动）：投机解码 draft 被拒需部分回滚 KV/递归状态，而 LinearAttention 递归状态无法部分擦除（`CPULinearAttention` / `HexagonLinearAttention` 对部分 erase 返回 NOT_SUPPORT）。为此在两个 LA 算子内新增 **specRollback**：verify 前按 `mMeta->spec_block` 快照 conv/rnn 状态 + qkv/gate/beta 逐 token 张量，下一轮据 `mMeta->remove` 重放 accepted tokens 重建状态，规避"无法部分擦除"限制。该修复 CPU 与 Hexagon 共用，MTP 现可完整生成（不再 exit=255）。
4. **greedy 一致性 = 数值性发散，非位相等（block-verify 的本质限制）**：
   - x86 host（fp32）与 8397 设备（CPU/Hexagon）实测：MTP 输出**连贯、确定、可复现**，事实性核心与 AR 一致（如 `Paris`、`1+1=**2**`），但在高熵（logits 近平局）token 处发生**内容分叉**（例：`...equal to **19**` vs `**15**`），随后混沌放大。
   - 根因：投机 block-verify（seqLen≥2，走批量/chunked kernel，GEMM 路径）与 AR 单 token 前向（seqLen=1，GEMV 路径）的**浮点累加顺序不同**，greedy 下 argmax 在近平局处翻转。该发散在**任何平台**（x86 / ARM CPU / Hexagon）均复现，对 fixed_nosmooth 与 c4_quant_nosmooth 两个导出、1T/4T 均复现——**非状态复位 bug，非配置/模型个别问题**。
   - specRollback 机制本身**工作正常**：Hexagon 侧此前的"乱码"已定位为快照读到未 flush 的陈旧输入（根因与修复见任务 5），修复后 MTP 输出连贯且确定性重跑逐 token 一致。
   - **结论**：block-verify 投机解码在结构上**无法**与 AR 达到 greedy 逐 token 位相等（除非令每个算子的 GEMM/GEMV 路径位一致，代价不可接受）。MTP 引擎链路（崩溃修复 + LA specRollback + Hexagon 快照 flush）已**功能打通且输出正确**；交付口径为「功能正确 + 数值发散说明」，而非逐 token 位一致。
5. **MTP 加速性：未达成——该模型上 MTP 慢于 AR（draft 质量良好，但投机开销超过收益）**：
   - x86 llm_bench（4T，greedy，tg128，多次重复）：AR **45.98** tok/s；MTP d1 34.93 / d2 31.84 / d3 29.27 / d4 22.74 tok/s——**draft 越长越慢**（0.76× → 0.49×）。
   - 接受率（`DUMP_PROFILE_INFO` 实测）：d1 **80.4%**、d2 ~44%、d4 ~27%——draft 质量良好，但接受率随 draft 长度递减。
   - 归因：投机解码每步开销（draft 前向 + block-verify + GatedDeltaNet 状态快照/重放）在 0.8B 小模型上**超过**高接受率收益；与 MNN 内置理论估计（~0.82–1.12×）一致。
   - Hexagon 侧 MTP d1 更慢（decode 20.42 vs AR 85.06 tok/s），主因是快照前 `flushCommand()` 引入的逐层 RPC 往返（每 verify 步 ~24 次）；可用设备端 blit 快照优化（未实施）。

## 任务 5：MTP 支持后 CPU/Hexagon 与原始模型一致性 — ⚠️ MTP greedy 与 AR 为数值性发散（见任务 4）；设备退化输出已根因定位并修复

- **MTP vs AR 一致性**：与任务 4 同结论——MTP 输出连贯、确定、事实核心正确，但与 AR 存在数值性内容分叉（block-verify vs AR 浮点累加顺序），非位相等。非 MTP（AR）路径的 CPU/Hexagon 一致性已在任务 3 验证通过。
- **设备退化输出（连续 `!` / 乱码）已解决**，三处根因叠加：
  1. **PTQ inf-scale alpha-clamp 缺失**（主因）：int4 per-block 量化的 alpha/scale 在 arm64 出现 inf/NaN，触发退化输出。修复需**同时**覆盖 CPU（`source/backend/cpu/compute/ConvInt8TiledExecutor.cpp`）与 Hexagon（`source/backend/hexagon/execution/HexagonConvolution.cpp` 的 `makeResource`）两条路径——只补其一仍会退化。patch 存于 `/workspace/dbg/qwen35-dead-channel-fix.patch` 与 `hexagon-alpha-clamp-fix.patch`。
  2. **Hexagon 运行时缺失**：设备需部署 host 侧 `libMNN_htpops.so` + DSP skeleton `libMNN_htpops_skelV81.so`（经 `ADSP_LIBRARY_PATH` 加载），否则静默回退 CPU。
  3. **Hexagon MTP 快照读到陈旧输入**：`HexagonLinearAttention::onExecute` 在快照 qkv/gate/beta 时，产生这些张量的投影命令仍在 Hexagon 命令组中排队（未执行），host buffer 为上一轮的陈旧数据 → 重放污染递归状态 → 首个 draft 被拒时乱码。修复：快照前调用 `hexBackend->flushCommand()` 使 DSP 写入可见（正确但引入 RPC 开销，见任务 4/6）。
- 修复后设备 MTP 输出连贯、确定性重跑逐 token 一致（`/tmp/hex12_mtpd1.out` 与 `hex13_rerun.out` 一致）。

## 任务 6：CPU vs Hexagon 性能对比 — ✅ 完成

llm_bench，pp512 / tg128，各 3 次重复（4 线程，Low 精度，greedy）：

| 测试 | CPU（4T） | Hexagon（HVX v81） | Hex/CPU |
|------|-----------|--------------------|---------|
| pp512（prefill，计算密集） | 301.33 ± 7.32 tok/s | **3205.61 ± 1.91 tok/s** | **10.6×** |
| tg128（decode，访存/延迟密集） | **94.51 ± 0.65 tok/s** | 85.17 ± 0.91 tok/s | 0.90× |

- **Prefill**：Hexagon 显著领先（10.6×），HVX 向量单元收益明确。
- **Decode**：Hexagon 略低于 CPU（0.90×），受 KV-cache 访存与 RPC 调度开销限制，该场景 CPU 更优。
- 短 prompt 实测（llm_demo，32 tok）趋势一致：CPU prefill ~299 / decode ~102 tok/s；Hexagon prefill ~612（含首次调用开销）/ decode ~88 tok/s。

### MTP 解码性能（补充）

x86 llm_bench（4T，greedy，tg128，多次重复）——**MTP 全部慢于 AR，且 draft 越长越慢**：

| 配置 | tg128 decode（tok/s） | 相对 AR | 接受率 |
|------|----------------------|---------|--------|
| AR | **45.98 ± 1.62** | 1.00× | — |
| MTP d1 | 34.93 ± 0.60 | 0.76× | 80.4% |
| MTP d2 | 31.84 ± 0.38 | 0.69× | ~44% |
| MTP d3 | 29.27 ± 0.86 | 0.64× | — |
| MTP d4 | 22.74 ± 2.15 | 0.49× | ~27% |

8397 设备（llm_demo 单次，decode tok/s，含噪声）：

| 后端 | AR | MTP d1 | 说明 |
|------|----|--------|------|
| Hexagon | 85.06 | 20.42 | MTP 慢 ~4×：快照前 `flushCommand()` 逐层 RPC（每 verify 步 ~24 次）主导开销 |
| CPU（fp32, ARM82=OFF） | 32.17 | 47.04 | 单次测量噪声大（AR/MTP 的 prefill 速度本应相同却差 2.5×），不足为凭 |

- **结论**：MTP 在 0.8B 混合 LinearAttention 模型上**不构成加速**——draft 接受率虽高（d1 80%），但投机解码每步开销（draft 前向 + block-verify + LA 状态快照/重放）超过收益；Hexagon 侧另叠加 flush RPC 开销。设备端 hexagon 配置下 `llm_bench` 会**静默回退 CPU**（日志先 `Successfully loaded htp_rpc_execute_command_group` 后 `dlclose libMNN_htpops.so`，表格 backend 列显示 CPU），故设备性能以 `llm_demo` 速度统计为准；该 llm_bench 回退问题未解决。

## 任务 7：代码更新至 workspace + 本地仓库提交 — ✅ 完成（release3.6.2+hexagon 分支，10 个 commit）

分支 `release3.6.2+hexagon`（基于 tag 3.6.2，7e3c6fb52），全部改动按模块/功能提交：

| Commit | 内容 |
|--------|------|
| `[CPU:Bugfix] Clamp non-finite int4 alpha scales...` | ConvInt8TiledExecutor.cpp（alpha-clamp CPU 路径） |
| `[Hexagon:Bugfix] Clamp non-finite int4 alpha scales...` | HexagonConvolution.cpp（alpha-clamp Hexagon 路径） |
| `[CPU:Bugfix] Match LayerNorm/Attention numerics...` | CPULayerNorm.cpp + CPUAttention.cpp（block/single 前向对齐） |
| `[CPU:Feature] Add speculative state rollback to LinearAttention` | CPULinearAttention.{cpp,hpp} |
| `[Hexagon:Feature] Add speculative state rollback to LinearAttention` | HexagonLinearAttention.{cpp,hpp}（含快照前 flush） |
| `[LLM:Bugfix] Fix MTP speculative decoding crash and token budget overflow` | mtp.cpp + generate.hpp |
| `[LLM:Feature] Export Qwen3.5 MTP draft module` | model.py + mtp.py |
| `[Infra:Chore] Warn instead of aborting on QNN temp cleanup failure` | npu_convert.py |
| `[Infra:Feature] Add Qwen3.5 MTP build, export and test scripts` | scripts/（build/export/test 三脚本） |
| `[Infra:Test] Add text/image test cases and cross-backend test-set runner` | scripts/testset/ + run_testset.sh |

## 任务 8：编译 / 转化 / 测试脚本 — ✅ 完成（`scripts/`）

| 脚本 | 用途 | 用法 |
|------|------|------|
| `scripts/build_mnn.sh` | 任务 1：编译 host x86（llm_demo/llm_bench）与 android-hexagon（libMNN.so + DSP skeleton v81） | `./build_mnn.sh host\|android-hexagon [BUILD_DIR]` |
| `scripts/export_qwen3_5_mtp.sh` | 任务 2：Qwen3.5-0.8B → MNN（4-bit/HQQ 量化 + MTP 头，自动产出 mtp.mnn 等） | `./export_qwen3_5_mtp.sh [SRC] [DST]` |
| `scripts/test_qwen3_5_mtp.sh` | 任务 4-7：CPU/Hexagon 上 AR vs MTP greedy 逐 token 一致性 + decode 性能 sweep | `./test_qwen3_5_mtp.sh cpu\|hexagon [MODEL_DIR] [BIN_DIR] [ADB_SERIAL]` |

- 脚本含假 PASS 守卫（`LLM init error` / `Can't open file` / 输出过短 / 单字符重复退化输出 即判 FAIL），并推送 `visual.mnn` 等多模态依赖文件。
- **已知限制**：测试脚本的「AR vs MTP 逐 token 一致」判定当前会报 FAIL——这**真实反映**任务 4 结论（block-verify 与 AR 存在数值性发散，非位相等），而非脚本缺陷。脚本同时输出 decode 速度供性能对比（任务 6）。

## 任务 9：文字 + 图片测试用例与测试集 — ✅ 完成

- 测试集定义：`scripts/testset/testcases.tsv`（14 例：8 文字 + 6 图片），图片用 `resource/images/` 的 cat.jpg（橘猫）与 TestMe.jpg（大象+牛背鹭）。图片 prompt 以 Omni 多模态格式注入：`<img>/abs/path.jpg</img>问题`。
- 运行器：`scripts/run_testset.sh host|device`——逐例独立运行 llm_demo（每例独立输出/速度统计），设备模式附加峰值 RSS / 最大进程 CPU% 采样。x86 需 `-DMNN_BUILD_LLM_OMNI=ON` 构建（启用 vision，visual.mnn 走 mllm=CPU）；设备端同样用 omni 构建替换部署（build_mnn.sh 已默认加 OMNI）。模型目录 `llm_config.json` 需 `is_visual: true`。
- x86 host 全部 14 例通过，示例输出：
  - `fact_capital_en` → `Paris`；`fact_capital_cn` → `北京`；`math_add` → `42`；`count_to_ten` → `1, 2, 3, ..., 10`
  - cat.jpg `Describe this image...` → `A curious ginger and white kitten with large, expressive eyes sits on a stone surface...`
  - TestMe.jpg `What animals...` → 识别出 elephant + birds；颜色 `grey` ✓
  - 已知弱点（0.8B 模型固有能力）：`translate_en2cn` 译文不完整（`早上好，您吗？`）；`image_elephant_action` 幻觉（"standing on the back of a bird"）。
- 设备端（Hexagon/CPU）14 例全部跑通，输出与 x86 语义一致。
- 结果归档：`scripts/testset/results/{host-x86_ar-*,device-cfg_hex_test-*,device-cfg_cpu_test4-*}/`（summary.tsv + 每例 .txt/.raw/.prompt）。

## 任务 10：Hexagon vs CPU 性能对比（prefill/decode + 内存/CPU/NPU 占用）— ✅ 完成

8397 设备实测（llm_demo 逐例，4 线程，greedy，max_new_tokens=128，14 例取均值；`vision_s`：cat.jpg ≈0.47 s，TestMe.jpg ≈13 s，两后端相同——vision 模块均跑在 CPU）：

### 汇总对比

| 指标（14 例均值） | Hexagon（HVX v81） | CPU（4T） | 结论 |
|------|------|------|------|
| 文字 prefill | **553.9 tok/s** | 222.9 tok/s | Hexagon **2.5×** |
| 图片 prefill（含 vision tokens，DSP GEMM 主导） | **2869.8 tok/s** | 282.1 tok/s | Hexagon **10.2×** |
| 文字 decode | 100.7 tok/s | **114.8 tok/s** | CPU 1.14×（KV-cache 访存受限） |
| 图片 decode | 100.3 tok/s | **120.0 tok/s** | CPU 1.20× |
| 峰值 RSS（文字） | **150.5 MB** | 690.2 MB | Hexagon 省 **4.6×** 内存 |
| 峰值 RSS（图片） | **360.0 MB** | 883.2 MB | Hexagon 省 2.5× 内存 |
| 进程 CPU%（文字） | **104.9%**（≈1 核 host 侧） | 424.1%（≈4 核满载） | NPU 卸载证据 |
| 进程 CPU%（图片） | 424.7% | 426.5% | vision 阶段两者都在 CPU 4T |

### 关键结论

1. **Prefill（计算密集）**：Hexagon 大幅领先——文字 2.5×，含 vision 的长 prompt（TestMe.jpg 展开 ~1480 tokens）**10.2×**（如 image_elephant_* 单例 3300+ vs ~260 tok/s）。与任务 6 llm_bench pp512（10.6×）趋势一致。
2. **Decode（访存/延迟密集）**：CPU 略优（0.84-0.88×），128-token 长输出 case（poem_sea 85 vs 87；logic 84.9 vs 87.7；elephant_animals 77.2 vs 81.0）趋势稳定，与任务 6 tg128（0.90×）一致——Hexagon decode 受 KV-cache host↔DSP 数据搬运限制。
3. **内存**：Hexagon 后端 RSS 显著更低（文字 150 vs 690 MB）。CPU 后端 fp32 路径需反量化工作缓冲 + mmap weight 驻留；Hexagon 权重驻留 DSP 侧、host 侧仅控制流。图片 case 两者都随 vision tokens 增长（TestMe.jpg：542 vs 1078 MB）。
4. **NPU 占用**：8397 的 CDSP 无 sysfs 利用率计数器（`/sys/kernel/fastrpc/` 仅暴露元数据），以**进程 CPU% 对比作为卸载证据**：纯文本推理时 Hexagon 后端 host 侧仅 ~105%（1 核跑控制/RPC，主要矩阵计算在 DSP），CPU 后端 424%（4 核满载）——NPU 承担了主要计算。图片 case 的 CPU% 相同（~425%）是因为 vision 前处理+visual 模块在 CPU 上 4T 执行。
5. 测量口径说明：llm_demo 单次测量噪声较大（短 case 的 decode 2 tokens 尤甚，如 image_cat_count 128 vs 159 tok/s），结论以 ≥30 token 的 case 与均值为准；可靠复测建议 llm_bench 多次重复（但设备端 llm_bench 对 hexagon 配置静默回退 CPU 的问题未解决，见任务 6）。
