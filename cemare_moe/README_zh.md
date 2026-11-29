# Alpamayo 1.5 相机消融

[English](README.md)

我在本地复现了 Alpamayo 1.5，并评估了不同视角对轨迹预测的影响。实验固定模型检查点，从两个方向改输入，一是增加后视，二是用后视替换前向长焦。

| 实习时的相机组合 | 平均 minADE₆ |
| --- | ---: |
| 前向广角、前向长焦、左侧和右侧（`4_cam`） | **0.927 m** |
| 全部七路（`7_cam`） | 1.376 m |
| 用后向长焦替换前向长焦（`cross_front_rt`） | 2.707 m |

实习时从十个 chunk 抽样，抽样设置共包含 1,000 个 clip。上表是各组合当时的汇总结果。配对比较使用所有待比组合共同成功的观察时刻，并逐组报告成功数。

[![Alpamayo 1.5 的相机输入和预测轨迹](../images/cemare_moe/camera_bev_example.png)](../images/cemare_moe/camera_bev_example.png)

*图示为 NVIDIA PhysicalAI 的一个实跑片段。上方是观察时刻的四路画面。彩线是同一片段在三种导航条件下的预测，黑线是真实轨迹。*

## 运行评测

参考[首页安装步骤](../README_zh.md)和[本地数据结构](../trajectory_moe/README.md#数据和权重)准备依赖和数据。需要从本地读取 Qwen3-VL 配置与处理器时可传 `--vlm-dir`。

```bash
python -m cemare_moe.inference_ade --model-dir "$A15_MODEL" --data-root "$DATA_ROOT" \
  --clip-id "$CLIP_ID" --t0-us 10000000 --cameras-config 4_cam \
  --visualize --output-image outputs/a15_bev.png

```

将 `CLIP_ID` 设为本地已解压且第 10 秒有数据的 clip，在仓库根目录运行下面的第一条命令新建单片段 `test.csv`。扩大对照时，每个唯一的 clip 与观察时刻写一行，时刻单位为微秒，各相机配置复用同一份清单。

```bash
printf 'clip_id,t0_us\n%s,10000000\n' "$CLIP_ID" > test.csv

python -m cemare_moe.run_multiple_clips --model-dir "$A15_MODEL" --data-root "$DATA_ROOT" \
  --manifest test.csv --cameras-config 4_cam --no-add-timestamp --output-dir outputs/a15_4cam
```

保持 `clip_id,t0_us` 清单和种子一致。增加后视可用 `4_cam_plus_rl`、`4_cam_plus_rr`、`4_cam_plus_rt` 或 `7_cam`。替换实验用 `cross_front_rl`、`cross_front_rr` 或 `cross_front_rt`，均保留前向广角和两路侧视，用一路后视替换前向长焦。

CSV 记录实际视角、观察时刻、minADE₆ 和失败原因。计算配对差值时，按 `(clip_id, t0_us)` 对齐各组成功记录。多 GPU 可用 `python -m cemare_moe.launch_parallel`，沿用模型、数据、样本清单和相机参数，通过 `--devices` 指定设备。

## 其他示例

目录中的[早期 R1 单片段示例](r1_inferrence.py)和 [R1 评测脚本](r1_inference_evaluation.py)使用原始 R1 模型。运行按片段选专家的解码器，可使用 [R1 MoE 推理入口](../README_zh.md#复现一个片段)。

运行 [1.5 notebooks](../notebooks/) 时，将内核工作目录设为 `notebooks/`，并在 `PYTHONPATH` 中加入仓库根目录以导入本地包。基础推理、相机数量和 VQA 三个 notebook 从当前目录读取带 `clip_id` 列的 `clip_ids.parquet`。导航示例读取仓内的[导航样本](../notebooks/nav_demo_samples.json)。这些示例还需要 1.5 模型和 PhysicalAI 数据，相机数量与 VQA 示例也会导入 `physical_ai_av`。
