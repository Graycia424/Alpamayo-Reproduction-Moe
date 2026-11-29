# 项目完整架构图与文件关系

## 📐 系统级架构图
```mermaid

%%{init: {'theme': 'dark', 'themeVariables': { 'clusterBkg': '#2d2d2d', 'clusterBorder': '#555555' }}}%%
graph TB
    Start["🎬 输入数据<br/>Video + History + Prompt"]
    
    subgraph DataPipeline["📦 数据处理管线"]
        direction LR
        Load["数据加载<br/>dataset.py<br/>──<br/>PhysicalAI<br/>Dataset"]
        Preprocess["预处理<br/>resample<br/>normalization<br/>collate"]
        Features["特征提取<br/>图像 → embeddings<br/>历史轨迹 → (XYZ,ROT)"]
    end
    
    subgraph OfflineAnalysis["🔍 离线分析阶段<br/>(一次性运行)"]
        direction LR
        Cluster["轨迹聚类<br/>clustering/<br/>cluster_gt_trajectories_*.py<br/>──<br/>K-Means on<br/>运动学特征<br/>(XY,速度,加速度)"]
        ClusterOut["聚类输出<br/>cluster_labels.csv<br/>clip_id|t0_us|cluster"]
    end
    
    subgraph Stage1Training["🟢 Stage 1: 单专家预训练<br/>(KV-After-CoC方案)"]
        direction TB
        Single["train_single_expert.py<br/>──<br/>Load: AlpamayoR1<br/>Replace: Expert (8L→轻量)<br/>Freeze: VLM<br/>Train: Expert only"]
        SingleM["train_single_expert_m.py<br/>DDP多卡版本"]
        SingleOut["输出: single_expert.pt"]
    end
    
    subgraph Stage1Alternative["🟡 Stage 1-Alt: Prefill 单专家"]
        direction TB
        Decoder["train_decoder_expert.py<br/>Prefill KV Cache<br/>8 层解码器"]
        DecoderM["train_decoder_expert_m.py<br/>DDP版本"]
        DecoderOut["输出: decoder_expert.pt"]
    end
    
    subgraph Stage1Cluster["🟤 Stage 1-Cluster: 特化专家"]
        direction TB
        ClusterTrain["train_cluster_expert.py<br/>──<br/>Filter by cluster_label<br/>特化训练"]
        ClusterOut2["输出: expert_0/1/2/"]
    end
    
    subgraph Stage2Training["🔵 Stage 2: 路由器训练<br/>(监督学习)"]
        direction TB
        Router["train_router.py<br/>冻结 VLM<br/>最后一个有效 prefill token 的表征<br/>MLP → 三个簇的 logits"]
        RouterOut["输出: router.pt<br/>路由决策网络"]
    end
    
    subgraph Stage3Training["🔴 Stage 3: 联合微调<br/>(端到端可导)"]
        direction TB
        MoE["train_moe_finetune.py<br/>冻结 VLM，联合训练路由器与专家<br/>逐样本加权的 Flow Matching 损失和路由交叉熵"]
        MoEM["train_moe_finetune_m.py<br/>DDP版本"]
        MoEOut["输出: router.pt 和 expert_*.pt<br/>每个专家检查点含动作投影"]
    end
    
    subgraph InferencePipeline["⚡ 推理阶段（在线）"]
        direction TB
        VLMForward["冻结的 VLM<br/>图像、提示与历史轨迹 → prefill 特征与 KV cache"]
        RouterForward["Prefill 路由器<br/>最后一个有效 token → MLP → 三个 logits"]
        Selection["Top-1<br/>按最高分选择一位专家"]
        ExpertForward["选中的 8 层解码器<br/>动作输入投影 → 专家 → 动作输出投影"]
        FlowMatching["Flow Matching<br/>从初始噪声积分得到动作，再还原轨迹"]
    end
    
    subgraph EvalPipeline["📊 评测体系"]
        direction TB
        EvalSamples["eval_sample_inference.py<br/>Alpamayo R1 基线 minADE"]
        EvalSamplesTime["eval_sample_inference_time.py<br/>──<br/>耗时分解:<br/>VisionEncoder<br/>Prefill<br/>CoC Generation<br/>Trajectory Decode"]
        
        EvalMoE["eval_moe.py ⭐<br/>──<br/>Router Accuracy<br/>Per-Expert minADE<br/>Expert Distribution<br/>输出: eval_moe_results.csv"]
        
        EvalExpert["eval_single_expert.py<br/>eval_single_expert_time.py<br/>──<br/>单专家零件评估"]
        
        EvalDecoder["eval_decoder_expert.py<br/>eval_decoder_expert_time.py<br/>Prefill 单专家"]
    end
    
    subgraph Inference["🎨 推理与可视化"]
        direction TB
        InfMoE["inference_moe.py<br/>──<br/>单样本推理<br/>+ BEV可视化"]
        InfMoEEval["inference_moe_eval.py<br/>──<br/>批量推理<br/>+ 统计分析"]
        InfVQA["inference_vqa.py<br/>──<br/>VQA验证<br/>(基于1.5)"]
    end
    
    subgraph Outputs["📈 输出成果"]
        direction TB
        Metrics["R1 实习原型<br/>聚类标签命中率 95.80%<br/>多数类基线 90.50%<br/>动作解码约 1.8 秒"]
        Viz["可视化<br/>──<br/>BEV轨迹<br/>Router决策<br/>CoT输出"]
        Logs["详细日志<br/>──<br/>训练曲线<br/>评测报告<br/>耗时分析"]
    end
    
    %% 连接关系
    Start --> DataPipeline
    DataPipeline --> OfflineAnalysis
    OfflineAnalysis --> Cluster
    Cluster --> ClusterOut
    
    ClusterOut --> Stage1Training
    ClusterOut --> Stage1Alternative
    ClusterOut --> Stage1Cluster
    
    Stage1Training --> Single
    Single --> SingleOut
    
    Stage1Alternative --> Decoder
    Decoder --> DecoderOut
    
    Stage1Cluster --> ClusterTrain
    ClusterTrain --> ClusterOut2
    
    SingleOut --> Stage2Training
    Router --> RouterOut
    
    RouterOut --> Stage3Training
    SingleOut --> Stage3Training
    MoE --> MoEOut
    
    MoEOut --> InferencePipeline
    InferencePipeline --> VLMForward
    VLMForward --> RouterForward
    RouterForward --> Selection
    Selection --> ExpertForward
    ExpertForward --> FlowMatching
    
    FlowMatching --> EvalPipeline
    FlowMatching --> Inference
    
    EvalPipeline --> EvalMoE
    EvalPipeline --> EvalSamples
    EvalPipeline --> EvalSamplesTime
    
    Inference --> InfMoE
    Inference --> InfMoEEval
    Inference --> InfVQA
    
    EvalMoE --> Outputs
    InfMoE --> Outputs
    InfMoEEval --> Outputs
    
    %% 颜色定义：深色背景 + 原高亮边框 + 白色字体
    classDef frozen fill:#4A2E00,stroke:#FF8C00,stroke-width:3px,color:#ffffff
    classDef trainable fill:#4A0024,stroke:#FF1493,stroke-width:3px,color:#ffffff
    classDef process fill:#0A3B18,stroke:#228B22,stroke-width:3px,color:#ffffff
    classDef eval fill:#3B003B,stroke:#8B008B,stroke-width:3px,color:#ffffff
    classDef inference fill:#0A2B4A,stroke:#4169E1,stroke-width:3px,color:#ffffff
    
    class VLMForward frozen
    class Single,SingleM,Decoder,DecoderM,Router,MoE,MoEM,ExpertForward,Selection trainable
    class DataPipeline,Cluster,FlowMatching process
    class EvalPipeline,EvalMoE,EvalSamples,EvalSamplesTime eval
    class Inference,InfMoE,InfMoEEval inference
```
---

## 代码和实验入口

| 任务 | 文件 |
| --- | --- |
| 准备 PhysicalAI 输入 | [数据读取](dataset.py)和[特征文件索引](features.csv) |
| 按驾驶模式训练专家 | [运动学聚类](trajectory_moe/clustering/)、[按簇训练专家](trajectory_moe/training/train_cluster_expert.py)和[prefill 路由训练](trajectory_moe/training/train_router.py) |
| 联合微调 | [单卡训练](trajectory_moe/training/train_moe_finetune.py)和[分布式训练](trajectory_moe/training/train_moe_finetune_m.py) |
| 运行 R1 推理和配对评测 | [单片段演示](trajectory_moe/inference/inference_moe.py)、[逐专家评测](trajectory_moe/evaluation/eval_moe.py)和[配对汇总](trajectory_moe/evaluation/compare_routes.py) |
| 查看 R1 结果 | [实习评测记录](trajectory_moe/DATASET_ANALYSIS.md)和[同预算对照步骤](trajectory_moe/README.md#相同预算下比较-top-1-与固定专家) |
| 运行 Alpamayo 1.5 相机消融 | [相机预设](cemare_moe/camera_presets.py)、[批量评测](cemare_moe/run_multiple_clips.py)和[实验说明](cemare_moe/README_zh.md) |
| 运行交互示例 | [基础推理](notebooks/inference.ipynb)、[相机数量](notebooks/inference_cam_num.ipynb)、[导航条件](notebooks/inference_nav.ipynb)和[视觉问答](notebooks/inference_vqa.ipynb) |

## 🔄 数据流向关键路径

### 路径 1：离线数据聚类（一次性）

```
原始轨迹数据
    ↓
cluster_gt_trajectories_*.py
    ├─ 提取运动学特征（XY、速度、加速度、曲率）
    ├─ K-Means 聚类（k=3）
    └─ 输出: cluster_labels.csv
            ├─ clip_id
            ├─ t0_us
            └─ cluster_label (0/1/2)
```

### 路径 2：训练流水线（3 阶段）

```
Stage 1: 单专家预训练
├─ 输入: AlpamayoR1 + cluster_labels.csv
├─ 冻结: VLM 主干
├─ 训练: 8 层专家及动作投影
├─ 损失: Flow-Matching MSE
└─ 按簇分别训练三个专家，单专家对照使用独立训练的检查点

Stage 2: 路由器训练  
├─ 输入: VLM + 轻量专家 + cluster_labels.csv
├─ 目标: 最后一个有效 prefill token 的特征 → 聚类标签
├─ 损失: CrossEntropy (监督学习)
└─ 输出: router.pt

Stage 3: MoE 联合微调
├─ 输入: VLM + Router + Experts + cluster_labels.csv
├─ 冻结: VLM
├─ 可训练: Router + Experts
├─ 损失: 路由交叉熵 + α × 逐样本加权的 Flow Matching 损失
└─ 输出: router.pt 和 expert_*.pt（各自包含两端动作投影）
```

### 路径 3：在线路由

实习评测使用 prefill 路由。冻结的 R1 骨干编码相机输入与历史轨迹，路由器从最后一个有效 token 的表征计算三个专家的分数。分数最高的专家接收 prefill KV cache，用 Flow Matching 为整个片段生成六条候选轨迹。

带 CoC 的路径使用打包的 `AlpamayoR1MoE` 检查点，可分别切换路由输入与专家解码上下文。[CoC 对照](trajectory_moe/README.md#coc-对照)

### 路径 4：评测管线

```
推理结果 (pred_xyz, pred_rot)
    + Ground Truth (gt_xyz, gt_rot)
    + Expert Selection (selected_expert)
    ↓
eval_moe.py
    ├─ 计算 minADE: min_k ||pred_xy[k] - gt_xy||_2.mean()
    ├─ 计算 Router Acc: (selected_expert == gt_cluster).mean()
    ├─ 统计 Per-Cluster 性能
    └─ 输出: eval_moe_results.csv + 统计报告
    ↓
实习记录
├─ 9,620 个 MoE 片段，平均 minADE 1.1134 m
├─ Prefill 路由命中率 95.80%，多数类基线 90.50%
└─ 轻量专家的轨迹解码阶段实测约 1.8 秒
```

---

## R1 解码耗时与轨迹误差

实习原型在动作解码阶段实测约 **1.8 秒**。同预算评测另外记录从片段载入后开始、到轨迹解码完成的总耗时。Top-1 与验证集选定的固定专家各调用一位专家、生成六条候选，按共同成功且完成预热的片段报告 P50 和 P95。[评测入口](trajectory_moe/evaluation/eval_moe.py) · [配对实验步骤](trajectory_moe/README.md#相同预算下比较-top-1-与固定专家)

R1 基线的 2,805 个片段平均 minADE 为 **0.8652 m**。实习 MoE 的 9,620 个片段平均为 **1.1134 m**。两组按 `(clip_id, t0_us)` 对齐后交集为零。逐片段的 Top-1 与固定专家对照用于衡量路由对轨迹误差的影响。[历史结果及样本对齐](trajectory_moe/DATASET_ANALYSIS.md#同片段上的轨迹误差)
