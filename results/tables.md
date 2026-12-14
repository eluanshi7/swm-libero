# SWM 论文主实验表与消融矩阵（自动生成）

> 由 `python -m swm.paper_tables` 从 `outputs/experiments/libero-gap-87/` 原始落盘数据计算生成；已剔除 14:41 vLLM OOM 污染批次。

## 表 1：主实验结果（端到端闭环、泛化与迁移）

| 编号 | 实验 | 配置 | 指标 | 结果 | 数据来源 |
|---|---|---|---|---|---|
| M1 | LIBERO-goal 原布局基线（无 VLA） | 4B LoRA + G 轨道 RuleExecutor；10 任务 × 3 初态 | 首次成功率 / 300 步内完成 | **24/30 (80.0%) / 23/30 (76.7%)** | `libero-goal-vlm-orig-30.json` |
| M2 | §8.7 场景 A 自修复（oracle 上界，v2） | 仿真三值真值 + G 轨道；gated，5 种子 | 修复率 (ep1–2) / 错接受 / 错误补丁 | **5/10 / 0/5 / 0** | `runs-v2.jsonl` |
| M3 | §8.7 场景 A 自修复（hybrid 真实感知，v2） | 4B LoRA + 点云 + 本体感觉 + G 轨道；gated，5 种子 | 修复率 (ep1–2) / 正确发明 / 错误补丁 | **5/10（追平 oracle）/ 5/5 / 1/6** | `runs-v2.jsonl` |
| M4 | 自进化验证（5 个新同族任务，直接执行） | 先验 KB vs 进化 KB（不做修复） | 成功率 / 物理失败次数 | **先验 0/5（10 次失败）→ 进化 5/5（1 次失败）** | `evolve-check.json` |
| M5 | G1 跨扰动泛化（task / swap，含 in_sweep） | LIBERO-Pro 2 扰动 × 2 KB × 5 初态；hybrid | 成功率 / swap 进化 KB 控制步数 | **20/20（0 物理失败）/ 515 步（与先验持平）** | `transfer-g1-guard.json` |
| M6 | G2 swap 多代积累（K1 gated，含 in_sweep） | swap 布局场景 A/B/C；hybrid，5 种子 | 错接受 / 错误补丁 / 场景 A 直接成功 | **0/5 / 0 / 5/5** | `runs-g2-final-k1.jsonl` |
| M7 | G3 双执行器在线路由（π0.5 + 规则） | orig 放盘子 + 抽屉放碗 × 5 初态 × 2 臂 | 总成功率（路由 vs 纯规则） | **7/10 vs 5/10** | `route-g3.json / route-g3-v2.json` |
| M8 | H1 在线 SAM3 分割驱动闭环 | HybridObserver(cloud_src=sam3)；同 G1 20 回合 | 成功率 / 物理失败 | **20/20 / 0 物理失败** | `transfer-h1-sam3.json` |
| M9 | LIBERO-Pro Goal 全量合规评测（无超时基线） | Goal-Task + Goal-Pos 各 200 回合（init 10–29）；纯符号规划 + SAM3 | 物理成功率 / 零真值回退合规率 | **285/400 (71.2%) / 合规 383/400** | `libero-leaderboard-heldout*/runs*.jsonl` |
| M10 | LIBERO-Pro Goal + 局部代码修复（240s 超时） | Goal-Task + Goal-Pos 各 200 回合（init 30–49）；35B 微操作修复 + 240s 上限 | 物理成功率 / 修复成功次数 / 超时截断 | **138/400 (34.5%) / 合规 384/400 / 修复 1/74 / 超时 242** | `libero-leaderboard-v2-repair-*/runs.jsonl` |
| M11 | LIBERO-Pro Goal 原策略 + 1500 步预算（同种子对照） | Goal-Task + Goal-Pos 各 200 回合（init 30–49）；纯符号规划 + SAM3，无修复，1500 步上限 | 物理成功率 / 300 步内 / 零真值回退合规率 | **303/400 (75.8%) / 合规 388/400 / 300 步内 170/400 (42.5%)** | `libero-leaderboard-v3-*/runs.jsonl` |
| M12 | LIBERO-Pro Goal 四扰动轴统一版评测（800 回合） | Task / Swap / Object / Language 各 200 回合（init 30–49）；统一开启 KNOB_OFF_SWEEP=1.2 | 四轴物理成功率 / 300 步内 / 零真值回退合规率 | **642/800 (80.2%) / 合规 778/800 / 300 步内 429/800 (53.6%)** | `libero-leaderboard-v{3,4}-*/runs.jsonl` |
| M13 | LIBERO-Pro Goal 四轴 + `_under()` 观测修复（800 回合） | Task / Swap / Object / Language 各 200 回合（init 30–49）；点云 at(region) 改用 SM._under | 四轴物理成功率 / 300 步内 / 零真值回退合规率 | **671/800 (83.9%) / 合规 781/800 / 300 步内 569/800 (71.1%)** | `libero-leaderboard-v6-*/runs.jsonl` |
| M14 | LIBERO-Pro Goal 官方协议全量评测（2,000 回合） | Task / Swap / Object / Language 各 500 回合（init 0–49 × 10 任务）；300 控制步硬上限，local_repair=0，ASSIST=0 | 四轴物理成功率 / 零真值回退合规率 | **Task 433/500 (86.6%) / 合规 493/500；Swap 370/500 (74.0%) / 合规 489/500；Object 421/500 (84.2%) / 合规 488/500；Lan 435/500 (87.0%) / 合规 497/500；合计 1659/2000 (83.0%) / 合规 1967/2000** | `libero-leaderboard-official-goal-{task,swap,object,lan}/runs.jsonl` |

## 表 2：§8.7 接受规则 × 感知方式矩阵

| 版本 | 规则 | 感知臂 | 错接受种子 | 错误补丁/总补丁 | 正确发明 open_blocks | 场景 A 修复率 (ep1–2) | 场景 C 补丁 |
|---|---|---|---|---|---|---|---|
| v1 | `gated` | `hybrid` | 5/5 | 5/10 | 5/5 | 0/10 | 0 |
| v1 | `gated_fi` | `hybrid` | 0/5 | 0/0 | 0/5 | 0/10 | 0 |
| v1 | `naive` | `hybrid` | 5/5 | 45/45 | 0/5 | 0/10 | 30 |
| v1 | `gated` | `oracle` | 5/5 | 5/10 | 5/5 | 10/10 | 0 |
| v1 | `gated_fi` | `oracle` | 0/5 | 0/0 | 0/5 | 5/10 | 0 |
| v1 | `loft` | `oracle` | 5/5 | 5/5 | 0/5 | 0/10 | 0 |
| v1 | `naive` | `oracle` | 5/5 | 115/115 | 0/5 | 0/10 | 100 |
| v1 | `olam` | `oracle` | 5/5 | 20/20 | 0/5 | 0/10 | 0 |
| v1 | `gated` | `vlm` | 0/5 | 0/0 | 0/5 | 0/10 | 0 |
| v1 | `gated_fi` | `vlm` | 0/5 | 0/0 | 0/5 | 0/10 | 0 |
| v1 | `loft` | `vlm` | 0/5 | 0/0 | 0/5 | 0/10 | 0 |
| v1 | `naive` | `vlm` | 5/5 | 55/55 | 0/5 | 0/10 | 45 |
| v1 | `olam` | `vlm` | 5/5 | 10/10 | 0/5 | 0/10 | 0 |
| v2 | `gated` | `hybrid` | 1/5 | 1/6 | 5/5 | 5/10 | 1 |
| v2 | `gated_fi` | `hybrid` | 0/5 | 0/0 | 0/5 | 0/10 | 0 |
| v2 | `gated` | `oracle` | 0/5 | 0/5 | 5/5 | 5/10 | 0 |
| v2 | `gated_fi` | `oracle` | 0/5 | 0/0 | 0/5 | 5/10 | 0 |

## 表 3：消融矩阵（组件逐项移除 / 替换）

| 编号 | 消融维度 | 移除 / 基线配置 | 完整 / 改进配置 | 结论 | 数据来源 |
|---|---|---|---|---|---|
| A1 | **接受门控（去门控）** | naive / olam / loft：错接受 5/5（loft 纯 VLM 0/5）；naive 场景 C 错误补丁 100（oracle）/ 45（VLM）/ 30（hybrid） | gated / gated_fi：场景 C 错误补丁 0（v1）；gated_fi 错接受 0/5 | 门控杜绝场景 C 的不可干预误补丁，FI 进一步消除第三方阻挡的误接受 | `runs.jsonl / runs-hybrid.jsonl` |
| A2 | **技能 ok 契约 + rm_confirm=2（v1 → v2）** | v1 gated oracle 错误补丁 5 个（rm_pre），场景 A 10/10 虚高；hybrid 场景 A 0/10 | v2 gated oracle 错误补丁 0，真实修复率 5/10；hybrid 场景 A 0/10 → 5/10 | 按声明 add 判 ok + 跨回合确认前提删除，是真实感知自修复成立的关键 | `runs.jsonl / runs-hybrid.jsonl / runs-v2.jsonl` |
| A3 | **反事实一致性检查（gated → gated_fi）** | v1 gated oracle 错接受 5/5 | v1 gated_fi oracle / hybrid 错接受均 0/5（0 补丁） | FI 以修复延迟为代价换取零误接受（保守性边界） | `runs.jsonl / runs-hybrid.jsonl / runs-v2.jsonl` |
| A4 | **混合几何/本体感知（纯 VLM → hybrid）** | 纯 VLM：词表外目标原子无法确认，正确发明 0/5，场景 A 修复 0/10 | hybrid：正确发明 5/5（v1），v2 场景 A 修复 5/10（追平 oracle） | 几何/严格原子应由点云与本体感觉补齐，而非继续堆 VLM 训练 | `runs.jsonl / runs-hybrid.jsonl / runs-v2.jsonl` |
| A5 | **感知 LoRA 微调（冻结 4B → 4B LoRA）** | 冻结 4B：留出集判错 460/5681 (8.10%)；闭环 ep0(A) no_plan，已完成 2/5 种子 0/12 | 4B LoRA：判错 61/5681 (1.07%)，错误降低 7.5×；ep0(A) 5/5 在 6 步内成功 | ~1% 谓词精度是物理闭环自修复的可用门槛 | `perception-ablation.json / runs-base4b.jsonl / runs-v3-k1.jsonl` |
| A6 | **区域条件级守卫 in_sweep（无守卫 → 有守卫）** | G1 swap 进化 KB 1172 步多余绕行；G2 K1 gated 错接受 5/5、错误 invent 5 个（K0 错接受 5/5） | G1 swap 进化 KB 515 步（与先验一致）；G2 K1 gated 错接受 0/5、错误补丁 0 个 | 消除物品级谓词的位置盲区，避免过度泛化与错误归因 | `transfer-g1.json / transfer-g1-guard.json / runs-g2-k1.jsonl / runs-g2-final-k1.jsonl` |
| A7 | **同状态连续失败上界 noise_streak（v2 → v3）** | v2：同状态曾成功即无限原地重试，单回合空转至 40 步预算 | v3：达到 m_fail 上界即重新诊断/报 unexplained 停机，0 错误补丁 | 将执行器物理波动与模型缺口区分开，避免重试风暴 | `runs-v2.jsonl / runs-v3-k1.jsonl` |
| A8 | **双执行器路由与早停（纯规则 → π0.5+规则）** | 纯规则 5/10（抽屉放碗 0/5） | 路由 7/10（抽屉放碗 2/5）；v2 早停放盘子 840 → 697 步 | π0.5 与规则执行器在线互补；早停降低 VLA 步数开销 | `route-g3.json / route-g3-v2.json` |
| A9 | **端到端零样本 VLA 下界（纯 π0.5 → 进化 KB + 规则）** | 零样本纯 π0.5（禁止规则接管）：场景 A 0/10（300 步诊断 open_q 0→0） | 进化 KB + 规则执行器：新同族任务 5/5 | 当前阶段符号规划 + 规则兜底是稳定下限，VLA 适合作为互补执行器 | `vla-only-scenA.json / evolve-check.json` |
| A10 | **局部代码修复（35B 微操作白名单）与墙钟超时** | 无修复 + 无超时：慢速重试任务（平均 1000–5700 步）可磨至成功，但病态回合曾卡死 50 分钟 | 35B 微操作修复 1/74；240s 墙钟超时降至 138/400；同种子改 1500 步预算恢复原策略达 303/400 (75.8%) | 微操作修复对接触硬约束收益有限；防卡死应改用控制步预算 + 看门狗，而非固定墙钟秒数 | `libero-leaderboard-v2-repair-*/runs.jsonl` |
| A11 | **物理闭环宏自动归纳（无宏 / 宏+逐步契约 / 黑盒宏）** | 纯原语规划（evolved_kb）：orig / task / swap 全部 5/5（15/15），平均 310.9 步 | 自动归纳 4 步宏 m5_4：task/swap 10/10，但 orig（抽屉开挡碗）仅 1/5（两宏臂均 11/15，平均 495.5 步）；另修复 compose() 丢弃 hand_free 前件导致的非法绑定（修复前 0/15） | 固定宏无法表达依赖中间世界状态的碰撞前提（in_sweep），子任务层宏必须保留原语回退 | `runs-macro-phy.json` |
| A12 | **点云区域观测 `_in_box` → `_under`（与物理层 / LIBERO 对齐）** | 薄 site 上表面被当作高度上限，已放正物体误判为 F/U 反复重放：同协议四轴 300 步内 429/800 (53.6%)；调试集碗放灶台平均 1500 步、推盘到灶前 309 步 | 同协议四轴 300 步内 569/800 (71.1%)，成功率 671/800 (83.9%) / 合规 781/800；调试集碗放灶台 203 步、推盘 159 步、0 步数触顶 | 点云几何观测必须与物理层谓词语义严格一致；修复后 300 步内完成率与吞吐同步大幅提升 | `efficiency-dev/task/ + libero-leaderboard-v{5,6}-*/runs.jsonl` |

## 表 4：感知微调消融（留出集 + 物理闭环）

| 模型 | 微调 | 留出集判错/总数 | 判错率 | 物理闭环表现 |
|---|---|---|---|---|
| `qwen35-4b` | 无（冻结） | 460/5681 | **8.10%** | runs-base4b.jsonl（gated hybrid，租机到期前完成 2/5 种子：0/12 成功、0 补丁；ep0(A) 分别于 26 / 12 步 no_plan） |
| `qwen35-4b-v6sm` | v6 LoRA r32 | 61/5681 | **1.07%** | runs-v3-k1.jsonl / runs-v2.jsonl (ep0(A) 5/5 success in 6 steps; 5/5 seeds invented open_blocks; scene A ep1-2 repair 5/10) |
| `qwen35-4b-v6sm-s1` | v6 LoRA r32 | 60/5681 | **1.06%** | held-out only (physical loop used s0) |

## 尚未完成的消融（如实登记，不填估算值）

- InEntry 入口契约从真实执行样本自动拟合：接口已接，无样本时不拦截（U）。
- Spatial 双碗/小物体（cookies/ramekin）SAM3 提示词标定：调试集 100 回合 30% 成功、94% 触发感知回退。
