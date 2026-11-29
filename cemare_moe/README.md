# Alpamayo 1.5 camera ablations

[中文](README_zh.md)

I reproduced Alpamayo 1.5 locally and evaluated trajectory prediction with different input views. The ablation uses the same checkpoint and changes the camera preset. This asks both whether adding rear views helps and whether a rear view can replace the front telephoto camera.

| Internship configuration | mean minADE₆ |
| --- | ---: |
| Front wide, front telephoto, left and right (`4_cam`) | **0.927 m** |
| All seven views (`7_cam`) | 1.376 m |
| Replace front telephoto with rear telephoto (`cross_front_rt`) | 2.707 m |

The original evaluation sampled ten chunks, with 1,000 clips in the sampling setup. These are historical aggregates for each preset. A paired comparison uses the observation times that succeeded under every compared preset, with success counts reported separately for each preset.

[![Alpamayo 1.5 camera inputs and predicted trajectories](../images/cemare_moe/camera_bev_example.png)](../images/cemare_moe/camera_bev_example.png)

*Four camera frames at the observation time from one NVIDIA PhysicalAI segment. The colored curves show predictions under three navigation conditions on that segment, and the black curve is ground truth.*

## Run the evaluation

Use the [repository setup](../README.md) and the [local dataset layout](../trajectory_moe/README.md#数据和权重). Set the model and data paths. Use `--vlm-dir` for a local Qwen3-VL processor/config directory if needed.

```bash
python -m cemare_moe.inference_ade --model-dir "$A15_MODEL" --data-root "$DATA_ROOT" \
  --clip-id "$CLIP_ID" --t0-us 10000000 --cameras-config 4_cam \
  --visualize --output-image outputs/a15_bev.png

```

To create a one-segment manifest, set `CLIP_ID` to an extracted clip with data at 10 s. Run the first command below once from the repository root to create a new `test.csv`. For a larger study, add one row per distinct clip and observation time in microseconds and reuse the file across presets.

```bash
printf 'clip_id,t0_us\n%s,10000000\n' "$CLIP_ID" > test.csv

python -m cemare_moe.run_multiple_clips --model-dir "$A15_MODEL" --data-root "$DATA_ROOT" \
  --manifest test.csv --cameras-config 4_cam --no-add-timestamp --output-dir outputs/a15_4cam
```

Repeat the batch command with the same `clip_id,t0_us` manifest and seed. For added cameras, use `4_cam_plus_rl`, `4_cam_plus_rr`, `4_cam_plus_rt`, or `7_cam`. For replacements, use `cross_front_rl`, `cross_front_rr`, or `cross_front_rt`. Each replacement keeps the front-wide and both side views and swaps the front telephoto.

The CSV reports the actual views, observation time, minADE₆, and any failure reason. Join successful rows across presets using `(clip_id, t0_us)` before calculating paired differences. For multi-GPU jobs, use `python -m cemare_moe.launch_parallel` with the same model, data, manifest and camera options, and specify the devices with `--devices`.

## Other examples

The earlier [R1 single-clip demo](r1_inferrence.py) and [R1 evaluator](r1_inference_evaluation.py) use the original R1 model. For the routed decoder, use the [R1 MoE entry point](../README.md#reproduce-a-segment).

For the [1.5 notebooks](../notebooks/), use `notebooks/` as the kernel working directory and include the repository root on `PYTHONPATH` so local packages resolve. The inference, camera-count and VQA notebooks read a local `clip_ids.parquet` with a `clip_id` column. The navigation notebook loads the bundled [navigation samples](../notebooks/nav_demo_samples.json). The notebooks need the 1.5 model and PhysicalAI clips, and the camera-count and VQA examples also import `physical_ai_av`.
