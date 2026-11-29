# Alpamayo R1 轨迹专家实验

在冻结的 Alpamayo R1 视觉语言骨干上，从真实轨迹提取运动学特征并聚类，随后按驾驶模式训练动作解码专家。推理时，prefill 路由器每个片段选择一位 8 层专家。实习评测中，**9,216 / 9,620** 个片段选中了聚类标签对应的专家，命中率 **95.80%**。轻量专家轨迹解码阶段实测约 **1.8 秒**。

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

## 权重估算与精度情景

- **单个 8 层专家的 BF16 解码器权重约 1.47 GB。** 按配置累加注意力、MLP 和归一化层的参数，共约 7.34 亿个参数。BF16 每参数占 2 字节，合计约 1.47 GB。动作输入输出投影、其他专家、VLM 和运行缓存另计。 [专家配置](training/train_decoder_expert.py#L38-L49)
- **在给定条件下，平均 minADE₆ 可减少约 0.036 m。** 历史评测中有 689 / 9,620 个片段选了专家 0 以外的专家。若固定专家为 0，在相同采样设置下改选片段平均少 0.50 m，其余片段误差相同，那么全体的平均降幅为 `689 ÷ 9,620 × 0.50 m ≈ 0.036 m`。其中 0.50 m 是情景假设。 [历史路由记录](evaluation/eval_moe_results.csv)

## CoC 对照

使用 `python -m trajectory_moe.inference.inference_moe_eval --checkpoint "$BUNDLED_MOE" --data-root "$DATA_ROOT" --manifest test.csv` 评估打包的 `AlpamayoR1MoE` 权重。用 `--router-input coc-image` 或 `image-only` 控制选专家时使用的特征，用 `--decoder-context coc` 或 `prefill` 控制专家解码的上下文。

`image-only` 需要按该输入训练的 `--router-checkpoint`，文件包含 `router_input` 和 `state_dict`。每个片段共享一次 CoC 和一次专家选择。先保持解码条件相同来比较路由方式，再固定路由输入来比较解码条件。

## 代码

- [运动学聚类](clustering/)和[专家及路由训练](training/)
- [评测](evaluation/)和[推理演示](inference/)
- [联合微调](training/train_moe_finetune.py)和 [DDP 微调](training/train_moe_finetune_m.py)使用相同的逐片段 Flow Matching 损失。各专家共用同一片段的插值时间和噪声，再由该片段的路由权重汇总。
