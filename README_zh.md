# Alpamayo 轨迹专家路由与相机消融

[English](README.md)

这是我基于 NVIDIA Alpamayo 做的实习项目。在 R1 上，我按驾驶模式训练轻量动作解码器，并实现 Top-1 路由，为每个片段选一位 8 层专家。在 Alpamayo 1.5 上，我搭建了本地推理和评测流程，用来研究哪些相机视角有助于轨迹预测。

| 实习结果 | 测量内容 |
| --- | --- |
| **约 1.8 秒** | 实习阶段的 R1 原型实测耗时，计时范围为动作解码阶段。 |
| **0.927 m minADE₆** | Alpamayo 1.5 使用前向广角、前向长焦和左右两路相机的评测结果。每个片段生成六条候选轨迹，取平均 XY 位移误差最小的一条。 |

[![四路相机画面及预测轨迹与真实轨迹的鸟瞰对比](images/cemare_moe/camera_bev_example.png)](images/cemare_moe/camera_bev_example.png)

*Alpamayo 1.5 实跑示例，使用 NVIDIA PhysicalAI 数据集中的一个片段。上方是观察时刻的四路画面。彩线是同一片段在三种导航条件下的预测，黑线是记录的真实轨迹。*

## R1 轨迹专家路由

R1 原型沿用 NVIDIA 的视觉语言骨干、轨迹表示和 Flow Matching 采样器。我按运动学特征对驾驶片段聚类，为每个簇训练一个解码器，再用骨干模型的 prefill 特征为整条轨迹选择一个解码器。

在同一批 9,620 个片段上，路由器有 9,216 次选中聚类标签对应的专家，命中率为 **95.80%**。始终选择样本最多的专家 0，命中 8,706 次，命中率为 **90.50%**。按片段路由**净多命中 510 个，提高 5.30 个百分点**。[逐片段记录](trajectory_moe/evaluation/eval_moe_results.csv)

在仓库根目录运行以下命令，只需 Python 标准库即可从四份 CSV 复算命中数与平均 minADE，并核对共同片段。MoE 的 9,620 个片段与 R1 基线的 2,805 个片段按片段 ID 和观察时刻求交集，共有 0 个。

```bash
python -m trajectory_moe.evaluation.summarize_records
```

为检验按片段选专家能否进一步降低轨迹误差，我实现了与验证集选定的固定专家的配对评测。两组在同一片段上使用相同的初始噪声，各生成六条候选轨迹。[R1 实验说明](trajectory_moe/README.md)

单个 8 层解码专家约有 7.34 亿个参数。按 BF16 每个参数 2 字节计算，**每个专家的权重约占 1.47 GB**。动作输入输出投影和运行时显存另计。

## Alpamayo 1.5 相机消融

本地评测固定模型权重，改变输入视角。各相机组合、实习结果和复现命令见[相机消融说明](cemare_moe/README_zh.md)。

## 复现一个片段

使用 Python 3.11、适配 GPU 的 CUDA 版 PyTorch、NVIDIA R1 模型和已解压的 PhysicalAI 数据。片段演示还需要训练好的项目权重。用训练片段和聚类标签分别训练三位专家和路由器，再做联合微调，默认输出 `moe_checkpoints/final/`，包含 `router.pt` 和 `expert_0.pt` 至 `expert_2.pt`。把 `R1_MOE` 指向该目录，从仓库根目录运行以下命令。[训练步骤和检查点路径](trajectory_moe/README.md#训练生成推理权重) · [数据目录结构](trajectory_moe/README.md#数据和权重)

```bash
python -m pip install -r requirements-inference.txt

python -m trajectory_moe.inference.inference_moe \
  --model-dir "$R1_MODEL" --moe-dir "$R1_MOE" --data-root "$DATA_ROOT" \
  --clip-id "$CLIP_ID" --t0-us 10000000 --output-image outputs/r1_bev.png
```

把四个变量填成你的本地路径和片段 ID。命令会输出所选专家和 minADE₆，并保存含候选轨迹和真实轨迹的 BEV 图。需要离线加载 Qwen3-VL 配置和处理器时可传入 `--vlm-dir`。

科研回看阶段补上了共用片段清单和初始噪声、固定专家与遍历所有专家的评测、配对结果汇总、相机配置覆盖率记录，以及联合训练中按片段应用路由权重的逻辑。

## 上游项目

[NVIDIA Alpamayo 代码](https://github.com/NVlabs/alpamayo) · [NVIDIA PhysicalAI 自动驾驶数据集](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) · [许可证](LICENSE)
