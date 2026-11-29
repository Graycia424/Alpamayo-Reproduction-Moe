# Alpamayo R1 轨迹专家实验

在冻结的 Alpamayo R1 视觉语言骨干上，我用真实轨迹的运动学特征给驾驶片段聚类，按簇训练解码专家。推理时，prefill 路由器为整个片段选择一位 8 层专家。实习原型的动作解码耗时约 **1.8 秒**。

在同一批 9,620 个片段上，prefill Top-1 与聚类标签一致的有 **9,216 个（95.80%）**。始终选专家 0 会命中 **8,706 个（90.50%）**。路由器多识别出 590 个属于簇 1 或 2 的片段，同时把 80 个簇 0 片段分给了其他专家，净多命中 **510 个（5.30 个百分点）**。[逐片段记录](evaluation/eval_moe_results.csv)

## 数据和权重

先按[仓库首页](../README_zh.md)安装依赖。模型目录使用 Alpamayo R1 权重。prefill MoE 目录包含 `router.pt` 及 `expert_0.pt` 至 `expert_2.pt`。每个专家检查点包含专家本体和动作输入、输出投影。

```text
$DATA_ROOT/
├── camera/<camera_name>/<clip_id>.<camera_name>.mp4
├── camera/<camera_name>/<clip_id>.<camera_name>.timestamps.parquet
├── labels/egomotion/<clip_id>.egomotion.parquet
└── metadata/clip_index.parquet
```

R1 输入为前向广角、前向长焦和左右侧视的历史帧。用 CSV 提供唯一的 `clip_id,t0_us`，其中 `t0_us` 是片段内观察时刻，单位是微秒。按 clip 划分和冻结验证集与测试集。按 chunk 选择数据时可通过 `--clip-index` 指定索引。

### 训练生成推理权重

用已有的三簇训练标签，或从[运动学聚类脚本](clustering/)生成含 `clip_id,t0_us,cluster_label` 的 CSV。为模型和数据设置上文的 `R1_MODEL`、`DATA_ROOT`，将 `CLUSTER_LABELS` 指向该 CSV。以下命令使用 Bash，从仓库根目录运行。训练数据位于默认的 chunk 0–179。若自选训练集，对三阶段传入相同的训练 chunk 范围，并在聚类时排除验证和测试 clip。

```bash
export PHYSICAL_AI_AV_ROOT="$DATA_ROOT"
train_args=(--base-model-dir "$R1_MODEL" --cluster-labels "$CLUSTER_LABELS"
            --clip-index "$DATA_ROOT/metadata/clip_index.parquet")
for cluster in 0 1 2; do
  python -m trajectory_moe.training.train_cluster_expert "${train_args[@]}" --cluster-id "$cluster"
done
python -m trajectory_moe.training.train_router "${train_args[@]}"
python -m trajectory_moe.training.train_moe_finetune "${train_args[@]}" --data-root "$DATA_ROOT"
export R1_MOE="$PWD/moe_checkpoints/final"
```

联合微调从 `cluster_expert_checkpoints/expert_{0,1,2}/checkpoint-9000/decoder_expert.pt` 分别加载三位专家，从 `router_checkpoints/final/router.pt` 加载路由器。专家训练默认每 1,000 步保存一次，运行至 10,000 步。联合微调将路由器、各专家及其动作投影写入推理入口所需的目录。[专家训练](training/train_cluster_expert.py) · [路由训练](training/train_router.py) · [联合微调](training/train_moe_finetune.py)

## 相同预算下比较 Top-1 与固定专家

从仓库根目录运行。先离线逐个运行验证集专家，按所有专家共同成功的片段选择平均 minADE₆ 最低的专家，将输出的 ID 填入 `FIXED_EXPERT`。然后在相同测试清单上实际运行两个在线模式。

```bash
r1_eval() {
  python -m trajectory_moe.evaluation.eval_moe \
    --model-dir "$R1_MODEL" --moe-dir "$R1_MOE" --data-root "$DATA_ROOT" \
    --seed 42 --num-traj-samples 6 --inference-steps 10 "$@"
}

r1_eval --manifest validation.csv --mode all --output outputs/validation_experts.csv
python -m trajectory_moe.evaluation.compare_routes select-fixed outputs/validation_experts.csv

r1_eval --manifest test.csv --mode top1 --output outputs/top1.csv
r1_eval --manifest test.csv --mode fixed --fixed-expert "$FIXED_EXPERT" --output outputs/fixed.csv
r1_eval --manifest test.csv --mode all --output outputs/all_experts.csv
python -m trajectory_moe.evaluation.compare_routes compare \
  --top1 outputs/top1.csv --fixed outputs/fixed.csv --all-experts outputs/all_experts.csv \
  --output outputs/paired.csv
```

两个在线模式各调用一位专家、生成六条候选，并使用由片段键和种子确定的相同初始噪声。计时从处理已加载的片段开始，到轨迹解码结束。Top-1 的延迟包括路由开销。汇总中 P50/P95 使用共同成功且已过预热的片段。可传 `--cluster-labels` 记录聚类标签和命中情况。

离线模式给每位冻结专家相同的 prefill 和噪声，为每位专家分别保存六条候选的误差。事后最佳专家提供路由改进空间。配对结果包括 Top-1、固定专家和逐专家的 minADE，汇总按 clip 重采样并报告覆盖率。用 `--save-trajectories` 保存代表片段的预测和真实轨迹，可结合逐专家误差检查失败原因。若同一片段有别的专家更准，检查路由或聚类标签。若所有专家都偏差较大，检查输入和训练覆盖。

官方基线可用 `python -m trajectory_moe.evaluation.eval_sample_inference`，独立训练的轻量单专家可用 `python -m trajectory_moe.evaluation.eval_single_expert`。它们接受相同的清单和采样参数，保留各自的推理条件。

### 改选专家的片段如何影响总体误差

历史评测的 9,620 个片段中，有 689 个选了专家 0 以外的专家。如果验证集选出的固定专家是 0，并且这 689 个片段的 minADE₆ 比固定专家平均低 0.50 m，其余片段的误差相同，那么总体平均差值（Top-1 减固定专家）就是 `689 / 9,620 × (−0.50 m) ≈ −0.036 m`。同预算对照会逐片段计算这个差值。[历史路由记录](evaluation/eval_moe_results.csv)

### 一个命中标签但轨迹误差较大的片段

片段 `69ae9ddd-62b0-4dc1-81ce-f4fa881ae6d1` 在第 6 秒的运动学簇为 0，路由也选了专家 0，但 minADE 为 **19.023 m**，是这批记录中的最大值。该行记录了被选专家的误差。对这个片段运行 `--mode all`，可检查其他专家在相同初始噪声下是否给出更接近真实轨迹的预测。若有，就能检验聚类标签是否指向误差最低的专家。若三位专家的误差都大，则应一起检查输入和各专家的训练覆盖。[原始记录](evaluation/eval_moe_results.csv#L4386)

## 单个专家的 BF16 权重

按当前配置累加注意力、MLP 和归一化层的参数，单个 8 层专家的解码器约有 7.34 亿个参数。BF16 每参数占 2 字节，权重约 **1.47 GB**。动作输入输出投影、其他专家、VLM 和运行缓存另计。[专家配置](training/train_decoder_expert.py#L38-L49)

## CoC 对照

使用 `python -m trajectory_moe.inference.inference_moe_eval --checkpoint "$BUNDLED_MOE" --data-root "$DATA_ROOT" --manifest test.csv` 评估打包的 `AlpamayoR1MoE` 权重。用 `--router-input coc-image` 或 `image-only` 控制选专家时使用的特征，用 `--decoder-context coc` 或 `prefill` 控制专家解码的上下文。

`image-only` 需要按该输入训练的 `--router-checkpoint`，文件包含 `router_input` 和 `state_dict`。每个片段共享一次 CoC 和一次专家选择。先保持解码条件相同来比较路由方式，再固定路由输入来比较解码条件。

## 实习回看

实习时，我想让轻量解码器分别学习不同的驾驶模式。真实轨迹里就有速度、加速度和转向信息，可以用来给训练片段分组。推理时，路由器根据当前观测和行驶历史，为整条轨迹选一位专家。后来读到 D³-MoE（2026 年 6 月）时，我看到它也用真实轨迹的运动学特征监督路由，但把横向和纵向运动分开，各自选择专家。[实习评测记录](DATASET_ANALYSIS.md) · [D³-MoE 方法](https://arxiv.org/html/2606.04884v1#S2.SS2)

回看那个命中簇 0、轨迹误差仍然很大的片段，我想知道，在相同输入下，另外两位专家会不会预测得更准？DeltaForge（2026 年 11 月）在 Alpamayo 1.5 上用各专家实际生成轨迹的误差训练路由器。我在这次回看中补了逐片段对照，让三个冻结专家从相同噪声出发，检验运动学簇指向的专家是否也给出了误差最低的轨迹。[DeltaForge 方法](https://arxiv.org/html/2611.11856v1#S3.SS4) · [逐片段评测](evaluation/eval_moe.py)

## 代码

- [运动学聚类](clustering/)和[专家及路由训练](training/)
- [评测](evaluation/)和[推理演示](inference/)
- [联合微调](training/train_moe_finetune.py)和 [DDP 微调](training/train_moe_finetune_m.py)使用相同的逐片段 Flow Matching 损失。各专家共用同一片段的插值时间和噪声，再由该片段的路由权重汇总。
