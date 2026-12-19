# Checklist

- [x] 设备非 MTP 基线（CPU/Hexagon）跑通，MTP config（`speculative_type:"mtp"`）已创建
- [x] HF 参考输出已生成（≥2 prompt，greedy，存 `/tmp/hf_ref.json`）
- [ ] CPU + MTP 运行无报错，输出与非 MTP greedy 一致
- [ ] CPU MTP 加速比已用 llm_bench 记录（MTP 开/关 decode tok/s）
- [ ] Hexagon + MTP 得出明确结论（支持 / 不支持+根因+可行性 / 限制点），附日志证据
- [ ] Hexagon MTP 若可用：输出一致性 + llm_bench 加速数据已记录
- [ ] MTP 开/关输出一致（投机解码无损），且与 HF 参考语义一致（首 token 或语义等价）
- [ ] 性能对比表（CPU/Hexagon × MTP 开关，prefill/decode tok/s）已写入任务书
- [ ] Hexagon 无 MTP 时明显快于 CPU（证明未整体回退 CPU）
- [ ] 全程无新增 tombstone、无残留 llm_demo/llm_bench 进程
- [ ] 任务书新增「任务 4/5/6 验证结论」章节，结论与数据可复现（命令+路径记录在案）