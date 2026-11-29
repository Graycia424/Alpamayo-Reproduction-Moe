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

## 📁 完整文件树与详细注释

```
Alpamayo-Reproduction-Moe/
│
├─── 🌐 根目录配置文件
│    │
│    ├─ README.md                     └─ 英文项目首页
│    ├─ README_zh.md                  └─ 中文项目首页
│    ├─ requirements.txt              └─ Python 依赖列表
│    ├─ LICENSE                       └─ 开源协议
│    └─ .gitignore                    └─ Git 忽略配置
│
├─── 📂 alpamayo_r1/                  【R1 模型核心包】
│    │                                └─ 包含最新的 Macro-MoE 实现
│    ├─ models/
│    │  ├─ alpamayo_r1_moe.py        ⭐ MoE 主模型定义
│    │  │   └─ AlpamayoR1MoE 类
│    │  │      ├─ 3×轻量级 Expert
│    │  │      ├─ Multimodal Router
│    │  │      └─ Flow Matching 采样头
│    │  │
│    │  ├─ alpamayo_r1.py            ← 基线 R1 模型（单专家）
│    │  ├─ action_in_proj.py          ← Action embedding 投影层
│    │  └─ token_utils.py             ← Token 处理工具
│    │
│    └─ helper.py                     ← 数据处理辅助函数
│         └─ get_processor()：VLM 处理器加载
│         └─ create_message()：Prompt 组装
│         └─ to_device()：设备转移
│
├─── 📂 alpamayo1_5/                  【1.5 基线包】
│    │                                └─ 原版单专家实现
│    ├─ models/
│    │  └─ alpamayo1_5.py             ← 1.5 模型定义
│    │
│    └─ helper.py                     ← 数据处理函数
│
├─── 📂 cemare_moe/                   【Alpamayo 1.5 复现体系】
│    │                                └─ 早期建立的基线评测框架
│    ├─ README.md                     └─ 1.5 项目文档
│    ├─ requirements.txt              └─ 1.5 依赖
│    └─ inference_*.py                └─ 1.5 推理脚本
│         ├─ inference_ade.py         └─ ADE 精度测试
│         ├─ inference_vitz.py        └─ 可视化推理
│         └─ inference_vqa.py         └─ VQA 功能验证
│
├─── 📂 trajectory_moe/               【R1 Macro-MoE 创新体系】⭐
│    │                                └─ 核心工作所在
│    │
│    ├─ README.md                     ← 项目核心文档
│    │   └─ 包含架构设计、创新点、实验结果
│    │
│    ├─── 📁 clustering/              【数据聚类分析工具】
│    │    │
│    │    ├─ cluster_gt_trajectories_xy.py
│    │    │  └─ 特征: X,Y 位置差异
│    │    │     用途: 基础空间聚类
│    │    │     输出: 3 个簇（跟车/停车/转向）
│    │    │
│    │    ├─ cluster_gt_trajectories_xy_av.py
│    │    │  └─ 特征: X,Y + 速度向量
│    │    │     用途: 考虑速度信息的聚类
│    │    │
│    │    ├─ cluster_gt_trajectories_k_av.py
│    │    │  └─ 特征: 路径曲率 K + 加速度
│    │    │     用途: 动力学特征聚类
│    │    │
│    │    ├─ cluster_gt_trajectories_ak_av.py
│    │    │  └─ 特征: 全部组合（完整特征）
│    │    │     用途: 最细粒度聚类
│    │    │
│    │    └─ kmeans_plan.py           └─ K-Means 实现细节
│    │        └─ hyperparameter: n_clusters=3
│    │        └─ output: gt_clustering_results_3/
│    │                   └─ cluster_labels.csv
│    │
│    ├─── 📁 training/                【三阶段训练脚本】
│    │    │
│    │    ├─── Stage 1: 单专家预训练 ───────────
│    │    │
│    │    ├─ train_single_expert.py   ⭐ [Stage 1.a]
│    │    │  ├─ 输入: AlpamayoR1 10B (冻结VLM)
│    │    │  ├─ 操作:
│    │    │  │  1. 替换为 8 层动作专家
│    │    │  │  2. 替换 action_in_proj (轻量化)
│    │    │  │  3. 替换 action_out_proj (轻量化)
│    │    │  │  4. 冻结 VLM
│    │    │  │  5. 训练新模块 (KV-After-CoC)
│    │    │  ├─ KV Cache: 来自 CoC 生成**后**
│    │    │  ├─ 损失函数: Flow-Matching MSE
│    │    │  ├─ 优化器: AdamW, lr=1e-4
│    │    │  ├─ max_steps: 10000
│    │    │  └─ 输出: single_expert.pt
│    │    │
│    │    ├─ train_single_expert_m.py ← [Stage 1.a-DDP]
│    │    │  └─ 差异: DistributedDataParallel 支持
│    │    │     使用: torchrun --nproc-per-node 4
│    │    │
│    │    ├─ train_decoder_expert.py  [Stage 1.b] Prefill 单专家
│    │    │  ├─ 架构: 8 层动作解码器
│    │    │  ├─ KV Cache: Prefill 阶段（CoC 前）
│    │    │  └─ 输出: decoder_expert.pt
│    │    │
│    │    ├─ train_decoder_expert_m.py← [Stage 1.b-DDP]
│    │    │
│    │    ├─ train_cluster_expert.py   [Stage 1.c] 特化专家
│    │    │  ├─ 输入: cluster_labels.csv
│    │    │  ├─ 过滤: 仅保留特定聚类的数据
│    │    │  ├─ 训练: 跟车专家 | 停车专家 | 转向专家
│    │    │  └─ 输出: expert_0/1/2/ 单独权重
│    │    │
│    │    ├─── Stage 2: 路由器训练 ──────────────
│    │    │
│    │    └─ train_router.py          ⭐ [Stage 2]
│    │       ├─ 输入: 冻结 VLM 最后一个有效 prefill token 的表征
│    │       ├─ Router: MLP，隐藏宽度 256，输出三个专家分数
│    │       ├─ 监督信号: cluster_label (GT)
│    │       ├─ 损失: CrossEntropy
│    │       ├─ 优化: AdamW, lr=1e-3
│    │       ├─ max_steps: 5000
│    │       └─ 输出: router.pt
│    │
│    │    ├─── Stage 3: MoE 联合微调 ──────────────
│    │    │
│    │    ├─ train_moe_finetune.py    ⭐ [Stage 3]
│    │    │  ├─ 配置:
│    │    │  │  ├─ 冻结: VLM
│    │    │  │  ├─ 可训练: Router + 所有 Experts
│    │    │  │
│    │    │  ├─ 输入数据:
│    │    │  │  ├─ Labeled clips (cluster_label)
│    │    │  │  └─ Video + history trajectory
│    │    │  │
│    │    │  ├─ 训练过程:
│    │    │  │  1. VLM Forward (frozen)
│    │    │  │  2. Router Forward (trainable)
│    │    │  │  3. 计算各专家逐样本的 Flow Matching 损失
│    │    │  │  4. 用各样本的软 Gumbel-Softmax 权重汇总
│    │    │  ├─ 联合损失: 路由交叉熵 + α × 加权轨迹损失
│    │    │  │
│    │    │  ├─ 优化器: AdamW, lr=1e-4
│    │    │  ├─ max_steps: 10000
│    │    │  └─ 输出: moe_checkpoints/final/
│    │    │            ├─ router.pt
│    │    │            ├─ expert_0.pt
│    │    │            ├─ expert_1.pt
│    │    │            └─ expert_2.pt（每个专家文件包含动作输入输出投影）
│    │    │
│    │    └─ train_moe_finetune_m.py  ← [Stage 3-DDP]
│    │       └─ 多卡分布式版本
│    │
│    ├─── 📁 evaluation/              【量化评测体系】
│    │    │
│    │    ├─ eval_sample_inference.py [基线单专家]
│    │    │  ├─ 模型: AlpamayoR1 (单一大专家)
│    │    │  ├─ 输入: Clips from chunks 101-110
│    │    │  ├─ 指标:
│    │    │  │  └─ minADE (minimum average displacement error)
│    │    │  │     公式: min_k ||pred_xy[k] - gt_xy||_2.mean()
│    │    │  ├─ 输出: eval_samples_results.csv
│    │    │  │   列: chunk, clip_id, t0_us, min_ade, coc
│    │    │  └─ 作用: 记录 R1 基线的轨迹误差
│    │    │
│    │    ├─ eval_sample_inference_time.py [基线耗时分解]
│    │    │  ├─ PyTorch Hook 插入:
│    │    │  │  ├─ Vision Encoder 前后
│    │    │  │  ├─ VLM Prefill 前后
│    │    │  │  ├─ CoC 生成完成前后
│    │    │  │  └─ Trajectory Decode 前后
│    │    │  ├─ 输出: eval_samples_inference_time_results_timing.csv
│    │    │  │   列: vision_encoder_s, prefilling_s, coc_generation_s, 
│    │    │  │        traj_decoding_s
│    │    │  └─ 作用: 分析 R1 基线各阶段耗时
│    │    │
│    │    ├─ eval_decoder_expert.py   [Prefill 单专家精度]
│    │    │  ├─ 模型: 加载指定解码器及动作投影检查点
│    │    │  ├─ 输出: eval_decoder_expert_results.csv
│    │    │  └─ 用途: 对标单个轻量专家
│    │    │
│    │    ├─ eval_decoder_expert_time.py [Prefill 单专家耗时]
│    │    │
│    │    ├─ eval_single_expert.py    [轻量专家精度] ⭐
│    │    │  ├─ 模型: 独立训练的轻量单专家
│    │    │  ├─ 指标: minADE
│    │    │  ├─ 输出: eval_light_expert_results.csv
│    │    │  ├─ 数据: 3 个不同 t0_us 偏移
│    │    │  └─ 作用: 记录单专家的逐片段轨迹误差
│    │    │
│    │    ├─ eval_single_expert_time.py [轻量专家耗时]
│    │    │  └─ 输出: *_timing.csv
│    │    │
│    │    ├─ eval_moe.py              ⭐⭐ [MoE 完整评估]
│    │    │  ├─ 配置:
│    │    │  │  ├─ 加载: AlpamayoR1 基座、独立路由器和专家检查点
│    │    │  │  ├─ Router: 已训练
│    │    │  │  └─ Experts: 3个预训练权重
│    │    │  │
│    │    │  ├─ 实习评测记录: eval_moe_results.csv
│    │    │  │  ├─ Prefill Top-1 命中聚类标签 9,216 / 9,620（95.80%）
│    │    │  │  ├─ 同片段始终选专家 0 命中 8,706 / 9,620（90.50%）
│    │    │  │  └─ 被选专家的平均 minADE 为 1.1134 m
│    │    │  └─ 同预算评测: 同一清单运行 top1 和 fixed，离线 all 模式记录各专家误差
│    │    │
│    │    └─ 其他评测脚本...
│    │       └─ 支持多角度细粒度评估
│    │
│    ├─── 📁 inference/               【推理与部署脚本】
│    │    │
│    │    ├─ inference_moe.py         ⭐ [单样本推理]
│    │    │  ├─ 输入参数:
│    │    │  │  ├─ --clip-id: 测试样本 ID
│    │    │  │  ├─ --t0-us: 时间戳
│    │    │  │  ├─ --model-dir 和 --moe-dir: R1 基座和 prefill MoE 检查点
│    │    │  │  └─ --output-image: 输出可视化路径
│    │    │  │
│    │    │  ├─ 功能:
│    │    │  │  1. 加载 R1 基座、路由器和三个专家
│    │    │  │  2. 读取片段并编码图像和历史轨迹
│    │    │  │  3. VLM prefill
│    │    │  │  4. Router Forward (选择专家)
│    │    │  │  5. Expert Forward (生成 Action)
│    │    │  │  6. Flow Matching 采样 (生成轨迹)
│    │    │  │
│    │    │  ├─ 输出:
│    │    │  │  ├─ 控制台:
│    │    │  │  │  └─ 输出路由模式、专家 ID 和该片段的 minADE
│    │    │  │  └─ 图像: 由 --output-image 指定的候选轨迹与真实轨迹 BEV
│    │    │  │
│    │    │  └─ 用途: 演示与调试
│    │    │
│    │    ├─ inference_moe_eval.py    [批量推理与评估]
│    │    │  ├─ 输入:
│    │    │  │  ├─ --checkpoint: 打包的 CoC MoE 检查点
│    │    │  │  ├─ --chunk-start/end: Clip 范围
│    │    │  │  ├─ --num-clips: 限制样本数
│    │    │  │  └─ --num-traj-samples: 采样次数
│    │    │  │
│    │    │  ├─ 功能:
│    │    │  │  1. 批量加载 Clips
│    │    │  │  2. 逐个运行推理
│    │    │  │  3. 计算 minADE
│    │    │  │  4. 统计平均值与分布
│    │    │  │
│    │    │  ├─ 输出: 含路由输入、解码条件、专家 ID、minADE 和状态的逐片段 CSV
│    │    │  │
│    │    │  └─ 用途: 性能验证与报告生成
│    │    │
│    │    └─ inference_vqa.py         [VQA 验证（1.5）]
│    │       ├─ 模型: Alpamayo1_5 (基线)
│    │       ├─ 功能:
│    │       │  1. 加载视频帧
│    │       │  2. 询问场景描述
│    │       │  3. 获取交通要素分析
│    │       │
│    │       ├─ 问题例如:
│    │       │  ├─ "Describe the scene."
│    │       │  └─ "What are the key traffic elements?"
│    │       │
│    │       └─ 作用: 验证 VLM 多模态理解能力
│    │
│    └─ plans/                         └─ 设计文档
│         └─ moe_architecture_design.md ← 详细的架构蓝图
│
├─── 📂 其他工具脚本
│    │
│    ├─ dataset.py                    【数据加载核心】
│    │  ├─ 功能:
│    │  │  ├─ PhysicalAIAVDatasetInterface 类
│    │  │  ├─ 动态加载 features.csv
│    │  │  ├─ 加载 clip_index.parquet
│    │  │  └─ 加载相机内外参
│    │  │
│    │  ├─ 路径动态解析 (修复):
│    │  │  ├─ 使用 pathlib.Path(__file__).parent.resolve()
│    │  │  ├─ 支持相对路径
│    │  │  └─ 避免硬编码 /data/ 或 /root/
│    │  │
│    │  └─ 输出: Video frames, positions, rotations
│    │
│    ├─ egomotion.py                  【自车运动计算】
│    │  └─ 根据 IMU/Lidar 数据计算自车移动
│    │
│    ├─ video.py                      【视频处理】
│    │  └─ 视频帧提取、转换
│    │
│    ├─ tf.py                         【坐标变换】
│    │  └─ 世界坐标 ↔ 车体坐标转换
│    │
│    ├─ interpolation.py              【轨迹插值】
│    │  └─ 轨迹重采样与平滑
│    │
│    ├─ features.csv                  【特征文件】
│    │  └─ 预计算的图像/轨迹特征
│    │
│    └─ requirements.txt              【依赖列表】
│         ├─ torch >= 1.13
│         ├─ transformers >= 4.30
│         ├─ pandas
│         ├─ numpy
│         └─ ...
│
└─── 📁 notebooks/                   【可选的分析笔记本】
     ├─ trajectory_analysis.ipynb     ← 聚类可视化
     ├─ metrics_evaluation.ipynb      ← 评估指标分析
     └─ timing_breakdown.ipynb        ← 耗时分解可视化

```

---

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

## 📊 关键文件间的依赖关系

```
train_single_expert.py
    ├─ import: alpamayo_r1.models.alpamayo_r1 (基座模型)
    ├─ import: dataset.PhysicalAIAVDatasetInterface
    ├─ import: alpamayo_r1.helper (处理函数)
    └─ 生成: single_expert.pt

train_router.py
    ├─ import: train_decoder_expert (复用 dataset/collate_fn)
    ├─ import: train_decoder_expert.build_model_with_light_expert
    └─ 生成: router.pt

train_moe_finetune.py
    ├─ import: train_decoder_expert (轻量专家定义)
    ├─ import: train_router (Router 定义)
    ├─ import: cluster_labels.csv (聚类标签)
    ├─ 依赖: single_expert.pt (Stage 1 输出)
    ├─ 依赖: router.pt (Stage 2 输出)
    └─ 生成: moe_checkpoints/final/

eval_moe.py
    ├─ import: train_decoder_expert (轻量专家定义)
    ├─ import: train_router.ExpertRouter
    ├─ 依赖: moe_checkpoints/final/ (MoE 模型)
    ├─ 依赖: cluster_labels.csv (GT 标签)
    └─ 输出: eval_moe_results.csv

inference_moe.py
    ├─ 默认使用 eval_moe.py 的 prefill 路由与轻量专家
    ├─ --checkpoint 切换到带独立路由与解码开关的打包模型
    └─ 输出由 --output-image 指定的 BEV 图

inference_vqa.py
    ├─ import: alpamayo1_5.models.alpamayo1_5.Alpamayo1_5
    └─ 用于: 验证基线 VQA 能力（1.5）
```

---

## R1 解码耗时与轨迹误差

实习原型在动作解码阶段实测约 **1.8 秒**。同预算评测另外记录从片段载入后开始、到轨迹解码完成的总耗时。Top-1 与验证集选定的固定专家各调用一位专家、生成六条候选，按共同成功且完成预热的片段报告 P50 和 P95。[评测入口](trajectory_moe/evaluation/eval_moe.py) · [配对实验步骤](trajectory_moe/README.md#相同预算下比较-top-1-与固定专家)

R1 基线的 2,805 个片段平均 minADE 为 **0.8652 m**。实习 MoE 的 9,620 个片段平均为 **1.1134 m**。两组按 `(clip_id, t0_us)` 对齐后交集为零。逐片段的 Top-1 与固定专家对照用于衡量路由对轨迹误差的影响。[历史结果及样本对齐](trajectory_moe/DATASET_ANALYSIS.md#同片段上的轨迹误差)
