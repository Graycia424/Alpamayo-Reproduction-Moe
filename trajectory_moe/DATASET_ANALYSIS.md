记录时间：2026-04-23

## 🗂️ 轨迹MoE数据集完整分类与指标记录

### 📊 评估数据集（Evaluation Datasets）

以下四份轨迹评测 CSV 以 `(clip_id, t0_us)` 标识样本，末尾各有四行汇总文字。复算时只读取片段 ID 和观察时刻有效的样本行。下列标准差按该次评测的全部样本计算（`ddof=0`）。

#### 1️⃣ [eval_samples_results.csv](evaluation/eval_samples_results.csv) - 基线 Decoder 评估
- **用途**：记录 Alpamayo R1 基线解码器的轨迹误差。
- **数据来源**：验证集
- **样本数**：2,805 个
- **指标**：
  - 平均 Min ADE：**0.865216 m**
  - 中位数：0.577160 m
  - 范围：[0.000960, 10.532852] m
  - 标准差：1.003071 m
- **文件结构**：chunk, clip_id, t0_us, min_ade, coc (Chain of Thought)

---

#### 2️⃣ [eval_light_expert_results.csv](evaluation/eval_light_expert_results.csv) - 轻量专家评估
- **用途**：记录单个轻量专家的轨迹误差。
- **数据来源**：验证集（与基线Decoder相同的2,805个样本）
- **样本数**：2,805 个
- **指标**：
  - 平均 Min ADE：**1.277633 m**
  - 中位数：0.831354 m
  - 范围：[0.043422, 13.727602] m
  - 标准差：1.374181 m
- **文件结构**：chunk, clip_id, t0_us, min_ade, coc

---

#### 3️⃣ [eval_decoder_expert_results.csv](evaluation/eval_decoder_expert_results.csv) - Prefill 单专家评估
- **用途**：记录 `eval_decoder_expert.py` 对单个解码检查点的评估。
- **数据来源**：验证集（相同的2,805个样本）
- **样本数**：2,805 个
- **指标**：
  - 平均 Min ADE：**1.685041 m**
  - 中位数：1.216379 m
  - 范围：[0.080478, 19.347637] m
  - 标准差：1.561450 m
- **文件结构**：chunk, clip_id, t0_us, min_ade

---

#### 4️⃣ [eval_moe_results.csv](evaluation/eval_moe_results.csv) - MoE 完整系统评估
- **用途**：MoE完整系统的性能评估（3个专家 + 路由器）
- **数据来源**：R1 MoE 评测集，按 `(clip_id, t0_us)` 计有 **9,620 个**片段。
- **关键指标**：
  - 平均 Min ADE：**1.113440 m**
  - 中位数：0.759660 m
  - 范围：[0.015203, 19.022785] m
  - 标准差：1.185764 m
  - **prefill 路由与运动学聚类标签一致**：9,216 / 9,620（**95.80%**）
- **文件结构**：clip_id, t0_us, gt_cluster, pred_cluster, router_correct, min_ade
- **聚类分布**：
  - **预测簇**：簇 0 有 8,931 个，簇 1 有 402 个，簇 2 有 287 个。
  - **真值簇**：簇 0 有 8,706 个，簇 1 有 513 个，簇 2 有 401 个。
- **备注**：包含地面真值簇标签和路由器预测，用于分析专家路由效能

---

### ⏱️ 推理时间评估数据集

#### R1 基线计时

[逐片段结果](evaluation/eval_samples_inference_time_results.csv) · [阶段耗时](evaluation/eval_samples_inference_time_results_timing.csv)
- **用途**：基线Decoder的推理时间分解
- **时间阶段**：Vision、Prefill、CoC、Decode 各阶段耗时

#### Prefill 单专家计时

[逐片段结果](evaluation/eval_decoder_expert_time_results.csv) · [阶段耗时](evaluation/eval_decoder_expert_time_results_timing.csv)
- **用途**：记录 prefill 单专家的视觉编码、prefill 和轨迹解码时间。

---

### 同片段上的轨迹误差

按 `(clip_id, t0_us)` 对齐，以下三份记录覆盖同一批 2,805 个片段。

| 评测记录 | 平均 minADE | 与 R1 基线的平均误差差值 |
| --- | ---: | ---: |
| [R1 基线](evaluation/eval_samples_results.csv) | 0.8652 m | 0 m |
| [单个轻量专家](evaluation/eval_light_expert_results.csv) | 1.2776 m | +0.4124 m |
| [Prefill 单专家](evaluation/eval_decoder_expert_results.csv) | 1.6850 m | +0.8198 m |

[MoE 评测](evaluation/eval_moe_results.csv)在另一批 9,620 个片段上的平均 minADE 为 **1.1134 m**。与上表按片段键求交集，共有 **0** 个共同片段。路由对轨迹精度的影响由同片段的 Top-1 与验证集选定的固定专家配对评估。[对照步骤](README.md#相同预算下比较-top-1-与固定专家)

### 路由对运动学聚类标签的命中情况

| 选择方式 | 命中数 / 片段数 | 命中率 |
| --- | ---: | ---: |
| 始终选专家 0（多数类） | 8,706 / 9,620 | 90.50% |
| Prefill Top-1 | 9,216 / 9,620 | 95.80% |

Top-1 命中了 590 个簇 1 或 2 的片段，同时把 80 个簇 0 片段分给了其他专家，合计净多命中 510 个，提高 5.30 个百分点。

---

### 🏗️ 训练数据集信息

聚类脚本将 `cluster_labels.csv` 写入指定的输出目录，训练脚本通过 `--cluster-labels` 读取这份文件。[聚类脚本](clustering/) · [路由训练](training/train_router.py)

#### 聚类标签数据集
- **文件**：cluster_labels.csv
- **样本数**：
  - 初期：174,620 个（不均衡）
    - Cluster 0: 154,338
    - Cluster 1: 9,756
    - Cluster 2: 10,526
  - 后期：174,620 个（平衡版本）
    - Cluster 0-2: 各58K个
- **用途**：为路由器和聚类专家提供监督信号

#### 训练数据集分割
- **Stage 1**：单专家预训练
  - 使用完整训练集
  - KV缓存策略不同（After-CoC vs Before-CoC）
  
- **Stage 2**：路由器训练
  - 使用带聚类标签的训练集
  - 监督信号：cluster_label (0/1/2)
  
- **Stage 3**：端到端微调
  - 使用完整训练集
  - 支持分布式训练 (DDP)

---


### 🎯 下一步改进方向

1. **改进聚类策略**
   - 尝试多维特征融合（不仅仅是曲率）
   - 动态聚类而非固定K-Means
   - 采用行为级别定义而非仅物理特征

2. **数据均衡**
   - 考虑采样策略重新平衡
   - 或使用类权重来补偿不均衡

3. **专家分工细化**
   - 定义更清晰的专家职责
   - 考虑4个或更多专家
   - 采用层次化专家结构

4. **逐片段检验专家分工**
   - 在相同输入、初始噪声和采样预算下，比较实际 Top-1 与验证集选定的固定专家。离线运行另外两位专家，检查命中聚类标签的片段是否也选到了误差最低的专家。

