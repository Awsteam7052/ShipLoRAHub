# B4 阶段一实验说明：LoRA Retrieval Baseline

本文档说明当前 `src/Phase-1` 的实验定位、pipeline、输入输出、参数敏感性分析与运行方法。冻结口径的条目清单见同目录 `PROTOCOL.md`，数值默认值见 `config.yaml`。

阶段二（按冻结的 `selection.json` 加载单个 LoRA 做测试集推理与 CLIP/FID 等指标）不在本目录实现。

---

## 1. 实验在论文中的位置

ShipLoraHub 的 20 折留一交叉验证（LOOCV）中，B4 是 **LoRA 检索基线**：

- 目标类别 \(T_k\) 视为未见船型。
- 候选池 \(M_{-k}\)：20 个已训练船型 LoRA 去掉 \(T_k\) 对应的那一个，共 19 个。
- 选择规则：只用该类 5 对 Support 图文，计算确定性去噪损失，取

\[
m^* = \arg\min_{i \in M_{-k}} L(m_i)
\]

- 推理时：SDXL 底模 + **唯一**选中的 \(m^*\)，LoRA scale 固定。

B4 不做多 LoRA 融合、CMA-ES、反向传播或少样本微调。Support 只用于检索；Test Prompt 与 Ground Truth 只用于阶段二评估，不得参与选模、改阈值或调参。

本目录实现的是指导文档中的 **阶段一：检索与冻结选择**。阶段二读取本阶段写出的 `selection.json`，不再重算损失。

---

## 2. 总体 pipeline

```text
                    ┌─────────────────────────────────────────┐
                    │  启动：加载 SDXL 底模（常驻 GPU）         │
                    │  注入 20 个 LoRA，全部 disable            │
                    └──────────────────┬──────────────────────┘
                                       │
         ┌─────────────────────────────┴─────────────────────────────┐
         │                                                           │
         ▼                                                           ▼
  正式检索 run_phase1                              敏感性分析 --sensitivity
  （config 中冻结的 t 与 scale）                    （时间步方案 × LoRA scale 网格）
         │                                                           │
         │  对每个目标 Fold k                                        │  对每个 Fold k
         │  1. 排除目标 LoRA                                         │  1. 排除目标 LoRA
         │  2. 缓存 5 张 Support 的 z0 / 文本 / 固定噪声               │  2. 缓存 union 时间步上的同一套输入
         │  3. 逐个 enable 19 个候选，算 L(m_i)                       │  3. 每个 scale 下逐个 enable 19 个候选
         │  4. argmin 冻结 selection.json                             │  4. 按各方案子集聚合损失
         │                                                           │  5. 计算 nested_holdout_loss
         ▼                                                           ▼
  output/selection_v001/                               output/sensitivity_v001/
  供阶段二只读加载                                      论文选参表（主指标矩阵）
```

两条路径共用同一套底模、同一套 LoRA 常驻策略、同一套 Support 预处理和同一套去噪损失定义。敏感性分析 **不覆盖** 正式 `selection.json`。

建议实验顺序：

1. `--sensitivity` 跑网格，得到 `nested_holdout_loss_mean` 表。
2. 按第 6 节规则选定时间步方案与 LoRA scale，写入 `config.yaml` 的 `retrieval.timesteps` / `retrieval.lora_scale`。
3. 升级或确认 `selection_version` 后跑正式 20 折检索。
4. 阶段二只读 `selection.json`。

---

## 3. 代码结构

```text
src/Phase-1/
├── run_phase1.py          # 唯一入口：正式检索 / 敏感性分析
├── config.yaml            # 路径与冻结超参
├── PROTOCOL.md            # 检索口径冻结清单
├── README.md              # 本说明
└── b4_phase1/
    ├── cuda_setup.py      # import torch 前屏蔽算力不足的 GPU
    ├── config.py          # 读取 YAML
    ├── hashing.py         # 文件 / JSON 指纹
    ├── data.py            # Support 配对、画布拟合、manifest 精确映射
    ├── text_encode.py     # CLIP 长文本分块（对齐 v3 推理脚本）
    ├── engine.py          # SDXL 加载、20 LoRA 常驻、单 adapter 切换
    ├── objective.py       # 固定噪声 + 确定性去噪 MSE
    ├── retrieve.py        # 单折 argmin 与正式 20 折调度
    ├── schemes.py         # 时间步方案、噪声种子、选参规则
    ├── sensitivity.py     # 网格评估与 nested_holdout 落盘
    └── artifacts.py       # 日志、CSV/JSON/YAML、环境指纹
```

Python 环境：`/root/miniconda3/envs/flux-moe/bin/python`（需 CUDA、diffusers、transformers、peft）。本机混插 GTX 950 与 A10G 时，入口会按算力 ≥ 7.5 只暴露 A10G。

---

## 4. 输入

### 4.1 数据根目录

`/mnt/LData/ShipLoraHub/Data/{ClassName}/`

| 子目录 | 用途 | 阶段一是否进入模型 |
|---|---|---|
| `few_shot_support/` | 5 对同名 `.png` + `.txt` | 是，仅用于检索损失 |
| `Prompts/` | 50 条测试提示词 | 否；只把文件名与哈希写入指纹 |
| `ground_truth_images/` | 50 张真实图 | 否；只把文件名与哈希写入指纹 |

20 个类别名必须与 `manifest.json` 的 `class_name` **完全一致**：

AircraftCarriers, BulkCarriers, CarCarriers, ContainerShips, CruiseShips, Destroyers, Dredgers, FishingVessels, Frigates, OffshoreSupportVessels, OilTankers, PassengerFerry, PatrolBoats, PilotBoats, RecreationalBoats, RescueVessels, ResearchVessels, Sailboats, Submarines, Tugboats。

### 4.2 Support 图文

- 配对规则：同一 stem、不同扩展名。
- 数量：每类恰好 5 对。
- 图像预处理（不缩放）：
  1. RGBA 铺到白色底后转 RGB。
  2. 高度 ≠ 512：居中裁剪或上下白边。
  3. 宽度 ≠ 1024：水平居中裁剪或左右白边；奇数余量放在右/下侧。
- 文本：UTF-8 全文；按 v3 脚本做 CLIP 75-token 分块拼接，不截断。检索不加 CFG、不加负向提示词。
- VAE：FP32，`latent_dist.mode()`，缩放后形状 `[1, 4, 64, 128]`。

### 4.3 模型与 LoRA

| 项 | 路径 |
|---|---|
| SDXL 底模（diffusers） | `/mnt/LData/SDXL_Model/model/stable-diffusion-xl-base-1.0` |
| 专家 LoRA 目录 | `/mnt/LData/SDXL_Model/model/expert_bank_lora` |
| 类别 ↔ 文件映射 | 同目录 `manifest.json`（禁止按排序或模糊文件名猜测） |

UNet / Text Encoder：FP16。VAE：FP32。

### 4.4 精度与设备

默认 `--device cuda:0`。进程内在屏蔽旧卡后固定使用可见 GPU 0（本机即 A10G）。

---

## 5. 正式检索逻辑

### 5.1 LoRA 常驻与留一

启动时把 20 个 Kohya SDXL LoRA 全部注入 UNet，随后全部 `disable`。

对 Fold \(k\)：

- 目标类 LoRA **始终 disable**。
- 评测候选 \(i\) 时只 `enable` 这一个 adapter，权重为 `lora_scale`（默认 0.75）。
- 评完后 disable，再切下一个候选。切换只改 adapter，不从磁盘反复装卸。

B4 是单专家检索。其余 19 个同时打开是 B3 等权融合，本实验不做。

### 5.2 调度器与固定噪声

- `EulerDiscreteScheduler`，`timestep_spacing=trailing`，`use_karras_sigmas=false`，`steps_offset=0`。
- 检索前 `set_timesteps(1000)`，使用训练离散表 `{999,…,0}`，不是 25 步推理表。
- 正式检索默认时间步：`t ∈ {150, 350, 600, 850}`。

噪声与 Euler 一致：

```text
sigma = sigma_of(t)
z_t   = z_0 + epsilon * sigma
z_in  = z_t / sqrt(sigma^2 + 1)
epsilon_hat = UNet(z_in, t, c; base + 单个 LoRA)
```

固定噪声种子：

```text
seed(j, t) = 20261107 + j * 10000 + t
```

`j` 为 Support 按文件名排序后的下标 0…4。同一 `(j, t)` 在所有候选、所有时间步方案中复用同一张噪声。

SDXL `add_time_ids` 与推理脚本一致：`[1024, 512, 0, 0, 1024, 512]`。

### 5.3 损失与选择

对每个候选、每个 Support、每个时间步：

```text
loss(j, t, i) = mean_{c,h,w} (epsilon_hat - epsilon)^2     # FP32
L(m_i)        = mean over 全部 (j, t)
```

正式检索为 5×4=20 项平均。NaN / Inf / 异常记 `status=failed`，不参与 argmin，不填假损失。有效候选不足 19 时该折 `selection_incomplete`，不冻结获胜者。损失完全相等时取更小的 `expert_id`。

UNet 前向按 chunk（默认 8，敏感性为 16）切分，避免长文本 × 多时间步一次打满显存。

### 5.4 正式检索输出

根目录：`/mnt/LData/ShipLoraHub/B4/output/selection_{version}/`

```text
selection_v001/
├── config.yaml
├── environment.json
├── data_inventory.json
├── candidate_scores_all.csv
├── retrieval_summary.csv
├── logs/phase1.log
└── fold_{ClassName}/
    ├── candidate_scores.csv
    ├── item_losses.json
    ├── selection.json          # 阶段二只读输入
    ├── run_config.yaml
    ├── input_manifest.json
    ├── support_cache_manifest.json
    ├── environment.json
    └── logs/fold.log
```

`candidate_scores.csv` 保留该折全部 19 个候选（含排名）。`selection.json` 关键字段：

| 字段 | 含义 |
|---|---|
| `status` | `selection_complete` / `selection_incomplete` |
| `excluded_target_lora` | 被留一排除的目标 LoRA 文件名 |
| `selected_lora` / `selected_lora_sha256` | 选中专家及哈希 |
| `selected_loss` | 最低去噪损失 |
| `runner_up_loss` / `loss_gap` / `relative_gap` | 次优与间隔 |
| `timesteps` / `lora_scale` | 本折实际使用的检索超参 |
| `support_manifest_sha256` / `config_sha256` | 数据与配置指纹 |

阶段二必须校验 `selected_lora_sha256`，不得重跑检索。

---

## 6. 参数敏感性实验

### 6.1 目的

为论文中 B4 的时间步数量与 LoRA scale 提供可追溯的选择依据。网格结果写在 `sensitivity_*` 目录，与正式选择隔离。

### 6.2 网格

| 因素 | 取值 |
|---|---|
| 时间步数量 | 10/12/14/16 |
| LoRA scale | 0.1/0.2/0.4/0.6/0.8/1.0 |

时间步方案（均落在 Euler 1000 步离散表上）：

4 步使用论文表；6/8/10 在 \([150, 850]\) 内等间隔取整。

实现上先对 **全部方案的时间步并集**（21 个 \(t\)）做一次前向，再按方案子集求平均，避免 4×6 次重复编码 Support。

每个 Fold × 每个 scale：对 19 个候选各算一遍并集损失，再派生 4 个方案的 \(L(m_i)\) 与嵌套留一指标。20 折全部跑完后，每个 `(方案, scale)` 对 20 个 Fold 取平均，得到主指标。

### 6.3 主指标 `nested_holdout_loss_mean`

Test Prompt、Ground Truth、CLIP、DINOv2、FID 不用于选超参（那些是阶段二主表）。5-shot 上最小的 \(L(m^*)\) 也不作主指标：scale 变大时所有候选损失往往一起下降。

主指标定义（每个 Fold、每个 `(方案, scale)`）：

1. 5 张 Support 再做留一：轮流拿出第 \(h\) 张。
2. 用其余 4 张按该方案时间步计算 \(L(m_i)\)，选出获胜 LoRA。
3. 在留出的第 \(h\) 张上，用同一方案时间步计算该获胜 LoRA 的去噪损失。
4. 对 \(h=1..5\) 取平均，得到该折的 `nested_holdout_loss`。
5. 对 20 个船型 Fold 再取平均（及标准差），得到 `nested_holdout_loss_mean` / `nested_holdout_loss_std`。

它衡量：当前超参选出的专家，能否解释 **同类、未参与检索的 Support 图**。越低越好。

### 6.4 从网格取最终超参

写入 `hyperparam_recommendation.json` 的规则：

1. **主指标** `nested_holdout_loss_mean` 最低。
2. 与最优相差相对 1% 以内的格子，取更大的 `mean_relative_gap`（第一名与第二名分得更开）。
3. 仍接近时：时间步更少，然后 scale 更接近正式协议参考值 0.75。

辅助诊断（不定胜负）：与 `t10_even` 的获胜一致率、Kendall \(\tau\)、相邻 scale 的获胜翻转率。

选定后，把 `config.yaml` 里 `retrieval.timesteps` 与 `retrieval.lora_scale` 改成该格子，再跑正式检索。

### 6.5 敏感性输出

根目录：`/mnt/LData/ShipLoraHub/B4/output/sensitivity_{version}/`

| 文件 | 内容 |
|---|---|
| `nested_holdout_loss_mean.csv` | 论文主表：每个 `(方案, scale)` 的 mean / std / n_folds |
| `nested_holdout_loss_mean_matrix.csv` | 行=时间步方案，列=scale，格内为 mean |
| `nested_holdout_loss_mean.json` | 同上结构化 |
| `nested_holdout_loss_by_fold.csv` | 每个 Fold × 方案 × scale 的原始 `nested_holdout_loss` |
| `fold_combos.json` / `grid_summary.csv` | 完整网格（含 gap、与 t10 一致性等） |
| `hyperparam_recommendation.json` | 按第 6.4 节规则给出的推荐格子 |
| `fold_{ClassName}/fold_metrics.json` | 单折 24 个格子；用于断点续跑 |
| `fold_{ClassName}/union_item_losses.json` | 该折各 scale 下 19 个候选的逐 `(support, t)` 损失 |

每完成一折就更新上述 CSV，中断后再次 `--sensitivity` 会跳过已有完整 `fold_metrics.json` 的折。

---

## 7. 使用方法

环境：

```bash
/root/miniconda3/envs/flux-moe/bin/python
```

工作目录可以是仓库根 `/mnt/LData/ShipLoraHub/B4`，也可直接用绝对路径调用入口。

### 7.1 数据与映射校验（不加载底模）

```bash
/root/miniconda3/envs/flux-moe/bin/python /mnt/LData/ShipLoraHub/B4/src/Phase-1/run_phase1.py --dry-run
```

### 7.2 参数敏感性（论文选参）

```bash
# 全网格：4 方案 × 6 个 scale × 20 折
/root/miniconda3/envs/flux-moe/bin/python /mnt/LData/ShipLoraHub/B4/src/Phase-1/run_phase1.py --sensitivity

# 只跑部分类别
/root/miniconda3/envs/flux-moe/bin/python /mnt/LData/ShipLoraHub/B4/src/Phase-1/run_phase1.py \
  --sensitivity --folds Dredgers,Tugboats

# 覆盖网格（仍写入 sensitivity 目录）
/root/miniconda3/envs/flux-moe/bin/python /mnt/LData/ShipLoraHub/B4/src/Phase-1/run_phase1.py \
  --sensitivity --timestep-counts 4,6,8,10 --lora-scales 0.5,0.6,0.7,0.8,0.9,1.0 \
  --output-dir sensitivity_t4-10_s05-10
```

`--output-dir` 为相对名时写到 `output_root` 下；为绝对路径时直接使用该目录。

主指标表：`output/sensitivity_v001/nested_holdout_loss_mean.csv`  
矩阵：`output/sensitivity_v001/nested_holdout_loss_mean_matrix.csv`

### 7.3 正式 20 折检索

先按敏感性结果改好 `config.yaml` 中的 `timesteps` 与 `lora_scale`。

```bash
# 全 20 折（默认跳过已 selection_complete 的折）
/root/miniconda3/envs/flux-moe/bin/python /mnt/LData/ShipLoraHub/B4/src/Phase-1/run_phase1.py

# 单折
/root/miniconda3/envs/flux-moe/bin/python /mnt/LData/ShipLoraHub/B4/src/Phase-1/run_phase1.py --folds Dredgers

# 强制重跑已完成折
/root/miniconda3/envs/flux-moe/bin/python /mnt/LData/ShipLoraHub/B4/src/Phase-1/run_phase1.py --folds Dredgers --force

# 指定 GPU（物理 PCI 序号；脚本会丢掉算力不足的卡）
/root/miniconda3/envs/flux-moe/bin/python /mnt/LData/ShipLoraHub/B4/src/Phase-1/run_phase1.py --device cuda:1
```

阶段二输入：`output/selection_v001/fold_{ClassName}/selection.json`。

### 7.4 常用命令行参数

| 参数 | 作用 |
|---|---|
| `--config` | YAML 路径，默认本目录 `config.yaml` |
| `--selection-version` | 覆盖正式检索版本号，如 `v002` |
| `--folds` | 逗号分隔类别名；默认全部 20 类 |
| `--sensitivity` | 跑网格，不写正式 selection |
| `--timestep-counts` / `--lora-scales` | 覆盖敏感性网格 |
| `--dry-run` | 只校验数据与映射 |
| `--force` / `--no-resume` | 正式检索的重跑控制 |
| `--device` / `--dtype` / `--vae-dtype` / `--output-root` | 设备、精度、输出根 |
| `--output-dir` | 本次运行结果目录（相对名相对 `output_root`） |

改检索时间步、scale、噪声种子或 Support 预处理后，应升级 `selection_version`，不要覆盖已冻结的 `v001`。

---

## 8. 默认超参一览（正式检索）

| 项 | 值 |
|---|---|
| 底模 | SDXL Base 1.0，diffusers，本地目录 |
| Support | 5 对，画布 1024×512，只裁剪/白边 |
| 候选数 | 每折 19（精确排除目标类 LoRA） |
| LoRA scale | 0.75（可被敏感性结果替换） |
| 检索时间步 | 150, 350, 600, 850 |
| 调度器 | Euler + trailing / simple |
| 损失 | latent 元素 mean，再对 (Support, t) mean；无 L1、无 CFG |
| 噪声种子基 | 20261107 |
| 并列打破 | `expert_id` 升序 |
| 失败策略 | 有效候选 < 19 则不冻结选择 |

`config.yaml` 末尾的 `phase2_record_only`（25 步、CFG 5.5、1024²、默认负向提示词）只写入指纹，阶段一检索不使用。阶段二必须沿用同一套生成配置。

---

## 9. 与阶段二的衔接

阶段一结束的充要条件：20 个 Fold 的 `selection.json` 均为 `selection_complete`，且 `candidate_scores.csv` 均有 19 行有效记录。

阶段二每个 Fold：

1. 读取并校验 `selection.json` 与 LoRA 哈希。
2. 只加载选中的一个 LoRA，scale 与阶段一一致。
3. 用该类 `Prompts/` 的 50 条文本、预冻结 seed 生成。
4. 与 `ground_truth_images/` 计算 CLIP-I、DINOv2、Clean-FID、CLIP-T、分类准确率等。

阶段二不得回写或修改阶段一的选择文件。
