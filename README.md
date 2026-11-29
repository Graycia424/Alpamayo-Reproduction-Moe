# Alpamayo trajectory MoE and camera ablations

[中文](README_zh.md)

I built this internship project on NVIDIA Alpamayo. For R1, I trained lightweight action decoders for different driving patterns and built a Top-1 router that selects one 8-layer decoder per segment. For Alpamayo 1.5, I built a local inference and evaluation pipeline to study which camera views help trajectory prediction.

| Internship result | What was measured |
| --- | --- |
| **About 1.8 s** | R1 prototype trajectory decoding time measured during the internship. The timing covers the action-decoding stage. |
| **0.927 m minADE₆** | Alpamayo 1.5 evaluation with front-wide, front-tele, left and right views. For each segment, minADE₆ is the lowest mean XY error among six sampled trajectories. |

[![Four camera frames and bird's-eye view of predicted and ground-truth trajectories](images/cemare_moe/camera_bev_example.png)](images/cemare_moe/camera_bev_example.png)

*Alpamayo 1.5 demo from one NVIDIA PhysicalAI dataset segment. The four frames are the views at the observation time. Colored curves show predictions for three navigation conditions on the same segment. The black curve shows the recorded trajectory.*

## R1 trajectory routing

The R1 prototype reuses NVIDIA’s vision-language backbone, trajectory representation and flow-matching sampler. I clustered driving segments by their kinematics, trained a decoder for each cluster, and used the backbone’s prefill features to select one decoder for the entire trajectory.

On the same 9,620 segments, the router matched the cluster label **95.80%** of the time (9,216 matches). Always choosing expert 0, the most frequent label, scored **90.50%** (8,706 matches). The router matched **510 more labels, a gain of 5.30 percentage points**. [Segment records](trajectory_moe/evaluation/eval_moe_results.csv)

From the repository root, use Python’s standard library to recompute these counts and mean minADE from the four bundled CSVs. The output also counts the shared segment keys. The 9,620 MoE segments and 2,805 R1 baseline segments have zero keys in common.

```bash
python -m trajectory_moe.evaluation.summarize_records
```

To test whether routing also improves trajectory accuracy, I implemented a paired comparison against one expert selected on validation data. Both modes decode six trajectories per segment with the same initial noise. [R1 experiment guide](trajectory_moe/README.md)

Each 8-layer decoder has about 734 million parameters. At two bytes per BF16 parameter, its weights occupy **1.47 GB per expert**. Action projections and runtime memory are counted separately.

## Alpamayo 1.5 camera study

The local evaluator varies camera inputs while holding the model weights fixed. See the [camera ablations](cemare_moe/README.md) for the view presets, internship results and repeatable evaluation commands.

## Reproduce a segment

Use Python 3.11, CUDA-enabled PyTorch, the NVIDIA R1 model and extracted PhysicalAI data. The segment demo also needs trained project weights. With your training segments and cluster labels, train the three cluster experts and the router, then run joint fine-tuning. Its default output `moe_checkpoints/final/` contains `router.pt` and `expert_0.pt` through `expert_2.pt`. Point `R1_MOE` at that directory. Run the commands from the repository root. [Training stages and checkpoint paths](trajectory_moe/README.md#训练生成推理权重) · [Dataset layout](trajectory_moe/README.md#数据和权重)

```bash
python -m pip install -r requirements-inference.txt

python -m trajectory_moe.inference.inference_moe \
  --model-dir "$R1_MODEL" --moe-dir "$R1_MOE" --data-root "$DATA_ROOT" \
  --clip-id "$CLIP_ID" --t0-us 10000000 --output-image outputs/r1_bev.png
```

Set the four shell variables to your local paths and clip ID. The command logs the selected expert and minADE₆ and writes the candidate trajectories and ground truth as a BEV figure. Use `--vlm-dir` to supply a local Qwen3-VL config and processor directory when needed.

The research review added the shared segment manifest and noise, fixed-expert and all-expert evaluation modes, paired-result reporting, camera coverage logging, and per-segment routing weights for joint training.

## Upstream

[NVIDIA Alpamayo code](https://github.com/NVlabs/alpamayo) · [NVIDIA PhysicalAI Autonomous Vehicles dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) · [License](LICENSE)
