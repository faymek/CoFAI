# ORFC-2446 — Soft-PQ 特征压缩

[六张 RD 图的原生 CTC 评测说明](../ctc/rd/README.md#native-ctc-workflow)包含 M2446 的 19 个权重、安装与多卡评测命令。

Soft-PQ（可微乘积量化）特征压缩，覆盖 **DINOv2**、**DINOv3** 和 **Qwen3-VL**。评测唯一权重格式为单个 `.npz`
（`R` + `codebooks` + `pmf`，可选 `norm_mode` / `n_prefix`），与 [`examples/orfc`](../orfc/) 对齐。

```text
examples/orfc_2446/
├── README.md                 # 本文件：总览
├── offline/                  # DINOv2/DINOv3 共用的训练与 artifact 工具
├── plan/                     # 标准 cofai-eval 计划
│   ├── dinov2/
│   └── dinov3/
├── dinov2/                   # DINOv2（ImageNet 分类 / VOC 分割）— 主复现入口
│   ├── README.md
│   ├── dinov2-orfc_2446.manifest.txt
│   ├── offline/
│   └── scripts/
└── dinov3/                   # DINOv3（ADE20K / NYUv2）
    ├── README.md
    ├── dinov3-orfc_2446.manifest.txt
    ├── configs/
    ├── lib/
    ├── offline/
    └── scripts/
```

| 子目录 | 任务 | 网盘 SoftPQ 权重 |
|--------|------|------------------|
| [dinov2/](dinov2/README.md) | ImageNet cls / VOC seg | 有（见下方下载） |
| [dinov3/](dinov3/README.md) | ADE20K / NYUv2 / COCO val 1k det（slot6） | 有（见下方下载） |

核心训练算法：`examples/orfc_2446/offline/soft_pq.py`；在线 codec：
`cofai.latent_codecs.OrthoRotationFeatureCodec`。

## 浅层 CTC 评测（M2446，ECVQ）

[浅层计划](shallow/plan/)覆盖 DINOv3 blk05 / slot 6 的 ADE20K、NYUv2、COCO val 1k 和 Qwen3-VL 8B blk08 / slot 9 的 MMStar。旧版 slot 6 计划保留原有的最近邻赋值。复现 [19 个历史点](shallow/reference_results.csv)请使用 `shallow/plan/` 下的 `ORFC-ECVQ` 计划和配套权重，启用 `ecvq: true`。这些权重分别存储赋值先验 `assignment_log_prior` 和 rANS 编码直方图 `pmf`。

| 层位 | 码率顺序 | 归一化 | PMF 拟合 |
|---|---|---|---|
| blk05 | K4、8、16、256，e32，λ 分别为 0.5、3、5、40 | 第 2 个 register 单独统计，其余 token 一组 | ADE 4,950 张 |
| blk08 | K4e64、K2e32、K4e32、K8e32、K16e32、K32e32、K256e32，λ=0.5 | 每图统计 | ImageNet 4,800 张 |

按 [DINOv3](../ctc/README-DINOv3.md) 和 [Qwen3-VL](../ctc/README-QWEN3VL.md) 的 CTC 说明准备数据、模型和任务头。将 `orfc_2446-shallow-ctc.zip` 解压至 `PROJECT_ROOT`，或用 `cofai-download` 的 `--base-url` 指定提供[清单](shallow/weights.manifest.txt)所列文件的镜像。默认 Qwen 模型为 `Qwen/Qwen3-VL-8B-Instruct`，本地模型可通过 `QWEN_MODEL_PATH` 指定。

```bash
export PROJECT_ROOT="$PWD"
export PYTORCH_ALLOC_CONF=expandable_segments:True
poetry run cofai-download examples/orfc_2446/shallow/weights.manifest.txt --verify
for plan in examples/orfc_2446/shallow/plan/*dinov3*.yaml; do
    poetry run cofai-eval "$plan" args.real=true args.multi_run=true || exit 1
done
```

24 GB 显卡上，连续加载 Qwen 的多个码率可能耗尽显存。MMStar 每个码率单独启动一个进程，使用默认的贪心生成和 512 token 上限。

```bash
for rate in K4_e64 K2_e32 K4_e32 K8_e32 K16_e32 K32_e32 K256_e32; do
    poetry run cofai-eval examples/orfc_2446/shallow/plan/mmstar*.yaml \
        args.real=true args.multi_run=false "args.output_dir=logs/$rate" \
        "model.qwen_codec.orfc_weights_path=$PROJECT_ROOT/weights/orfc_2446/qwen3vl_blk08/$rate.npz" || exit 1
done
```

DINOv3 的汇总位于 `logs/<plan>/summary.json`，MMStar 的逐点结果位于 `logs/<rate>/<plan>/result.json`。

## 权重格式

| 产物 | 用途 |
|------|------|
| **`.npz`** | **唯一评测/发布格式** — 在线 Engine 与离线 test/replay 均只读此文件 |
| `.pt` | 可选训练 resume（`--keep_pt`）；**不参与评测、不上传** |

## 下载数据与权重

清单默认从 [CoFAI-share](https://medialab.sjtu.edu.cn/files/CoFAI-share/) 按相对路径拉取。
SoftPQ zip 位于 [`weights/orfc_2446/`](https://medialab.sjtu.edu.cn/files/CoFAI-share/weights/orfc_2446/)。

```bash
# DINOv2
poetry run cofai-download examples/orfc_2446/dinov2/dinov2-orfc_2446.manifest.txt
bash examples/orfc_2446/dinov2/scripts/unzip_softpq_weights.sh

# DINOv3
poetry run cofai-download examples/orfc_2446/dinov3/dinov3-orfc_2446.manifest.txt
mkdir -p weights/orfc_2446/dinov3_vitl16_ori
unzip -jo weights/orfc_2446/dinov3_vitl16_ori.zip \
  'blk23_*.npz' \
  -d weights/orfc_2446/dinov3_vitl16_ori
mkdir -p weights/orfc_2446/dinov3_vitl16_slot6
unzip -jo weights/orfc_2446/dinov3_vitl16_slot6.zip \
  'blk05_*.npz' \
  -d weights/orfc_2446/dinov3_vitl16_slot6

# 数据集 zip 仍需手动解压
unzip data/ImageNet_val_sel500.zip -d data/
unzip data/VOC2012_sel100.zip -d data/
unzip data/ADE20K.zip -d data/
unzip data/NYU_subset_for_training_depth_head.zip -d data/
unzip data/coco_val_1k.zip -d data/
```

解压后目录：

```text
CoFAI/
├─ data/
│   ├─ ImageNet_val_sel500/
│   └─ VOC2012_sel100/
└─ weights/
    ├─ dinov2/                 # backbone + 分类/分割头
    └─ orfc_2446/
        ├─ dinov2_vitl14_ori/*.npz
        ├─ dinov2_vitg14_ori/*.npz
        ├─ dinov3_vitl16_ori/*.npz
        └─ dinov3_vitl16_slot6/blk05_K{4,8,16,256}_e32.npz
```

详细在线/离线命令见 [dinov2/README.md](dinov2/README.md)。DINOv3 见
[dinov3/README.md](dinov3/README.md)。

## 与经典 ORFC（OPQ）的关系

[`examples/orfc/`](../orfc/) 实现经典 ORFC：在归一化特征上交替执行硬分配
K-means 与正交 Procrustes，学习旋转矩阵 \(R\) 和分组 PQ 码本 \(C\)，直接最小化
量化前后特征的重建误差：

\[
\min_{R,C}\left\|Y-Q_C(YR)R^\mathsf{T}\right\|_2^2,\qquad
R^\mathsf{T}R=I.
\]

ORFC-2446 保留相同的正交旋转与分组 PQ 结构，但改变了参数学习方式：

1. 先用经典 ORFC/OPQ 得到 \(R\) 与码本的 warm start；
2. 训练时前向仍选择硬码字，反向通过带温度退火的 softmax
   straight-through estimator 传播梯度；
3. 启用率失真训练时，码字选择同时考虑欧氏距离和熵代价：
   \[
   \operatorname*{arg\,min}_k
   \left(\lVert z-c_k\rVert_2^2+\frac{-\log_2 p_k}{\lambda}\right),
   \]
   总体优化目标为 \(J=R_{\text{bits}}+\lambda D\)；
4. 默认的 \(D\) 不是输入特征 MSE，而是原始特征与重建特征经过
   `FrozenTail` 后的输出差异；`--mse_loss` 可退化为直接特征 MSE。

训练完成后，两者都将 \(R\)、`codebooks` 和按硬分配统计的 `pmf` 导出到
`.npz`。因此它们在评测阶段共享
`cofai.latent_codecs.OrthoRotationFeatureCodec`，执行相同的
“归一化 → 正交旋转 → 分组 PQ → 静态熵编码”流程；主要区别在训练目标与优化方法，
而不是在线码流结构。
