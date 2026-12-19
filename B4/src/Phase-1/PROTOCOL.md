# B4 阶段一冻结协议：LoRA Retrieval

本文件冻结阶段一检索口径。阶段二只读取本阶段写出的 `selection.json`，不再重算候选损失。

## 1. 任务

对每个目标类别 Fold \(k\)：

- 从 `manifest.json` 精确排除该类 LoRA，得到 19 个候选。
- 用该类 `few_shot_support` 的 5 对图文计算确定性去噪 MSE。
- \(m^* = \arg\min_i L(m_i)\)。
- 不加多 LoRA 融合、CMA-ES、反向传播或 L1 正则。
- Test Prompts 与 Ground Truth 不参与选择；只把文件清单哈希写入数据指纹。

## 2. Support 预处理

目标画布固定 **1024 × 512**，不缩放：

1. RGBA 铺到白色底后转 RGB。
2. 高度 > 512：垂直居中裁剪；高度 < 512：上下白边填充。
3. 宽度 > 1024：水平居中裁剪；宽度 < 1024：左右白边填充。奇数像素余量放在右/下侧。

VAE 在 FP32 下用 `latent_dist.mode()` 取确定性 latent，再按模型 `scaling_factor` / `shift_factor` 缩放。处理后 latent 形状为 `[1, 4, 64, 128]`。

## 3. 文本条件

复用 `tools/v3_sdxl_euler_simple_interactive_inference.py` 的 CLIP 长文本分块：75 个内容 token 一块，BOS/EOS 后长度为 77，沿 token 维拼接，不截断。

检索 **不使用** CFG 与负向提示词。SDXL `add_time_ids` 与推理脚本一致：

```text
[width, height, 0, 0, width, height] = [1024, 512, 0, 0, 1024, 512]
```

## 4. 调度器与时间步

- 调度器：`EulerDiscreteScheduler`，`timestep_spacing=trailing`，`use_karras_sigmas=False`，`steps_offset=0`。
- 检索前执行 `set_timesteps(1000)`，使用完整训练离散表，**不是** 25 步推理表。
- 固定时间步：`t ∈ {150, 350, 600, 850}`，必须出现在该离散表中。
- 噪声构造（与 Euler `add_noise` / `scale_model_input` 一致）：

```text
sigma = sigma_of(t)
z_t   = z_0 + epsilon * sigma
z_in  = z_t / sqrt(sigma^2 + 1)
epsilon_hat = UNet(z_in, t, c; base + one LoRA)
```

## 5. 固定噪声

对排序后的 Support `j=0..4` 与离散时间步 `t`：

```text
seed(j, t) = noise_seed_base + j * 10000 + t
noise_seed_base = 20261107
```

同一 `(j, t)` 在 4/6/8/10 步方案中复用同一噪声。

在 CPU 上用 `torch.Generator` + `randn` 生成与 `z_0` 同形状的 FP32 噪声。19 个候选复用同一组噪声。

## 6. 损失

```text
loss(j, s, i) = mean_{c,h,w} (epsilon_hat - epsilon)^2     # FP32
L(m_i)        = mean_{j=1..5, s=1..4} loss(j, s, i)
```

出现 NaN / Inf / 异常的候选记 `status=failed`，不参与 argmin，不得手工填损失。

`require_all_candidates=true`：有效候选不足 19 时该折 `status=selection_incomplete`，不冻结获胜 LoRA。

并列：损失完全相等时取更小的 `expert_id`（`tie_break=expert_id_asc`）。

## 7. LoRA

- 映射：只认 `manifest.json` 的 `class_name` → `file`。
- 启动时把 20 个 LoRA 全部挂入 UNet 并 `disable`。Fold `k` 的目标 LoRA 始终 disable。
- 评测候选 `i` 时只 `enable` 这一个 adapter，scale 默认 **0.75**。B4 是 `argmin L(m_i)`，不能把其余 19 个同时打开（那是 B3 等权融合）。
- 切换候选只改 adapter 开关，不再反复从磁盘注入/删除权重。

## 8. 产物

```text
{output_root}/selection_{version}/
  config.yaml
  environment.json
  data_inventory.json
  candidate_scores_all.csv
  retrieval_summary.csv
  logs/phase1.log
  fold_{ClassName}/
    candidate_scores.csv
    item_losses.json
    selection.json
    run_config.yaml
    input_manifest.json
    environment.json
    logs/fold.log

{output_root}/sensitivity_{version}/
  grid_summary.csv
  hyperparam_recommendation.json
  fold_combos.json
```

## 9. 敏感性分析与选参（不进入正式 selection.json）

网格：时间步数量 `{4,6,8,10}` × LoRA scale `{0.5,0.6,0.7,0.8,0.9,1.0}`。

- `t4_paper = [150, 350, 600, 850]`
- `t6/t8/t10`：在 `[150, 850]` 上等间隔取整

不能用 Test Prompt、Ground Truth、CLIP、DINOv2、FID 选超参（那些是阶段二主表，会泄漏）。
不能用 5-shot 上的最小 `L(m*)` 做主指标（会偏向把所有候选损失一起压低的 scale）。

正式选参：

1. 主指标 `nested_holdout_loss_mean`：5 张 Support 留一，用 4 张检索、在留出的 1 张上评估获胜 LoRA 的去噪损失，再对 20 个船型 Fold 取平均。越低越好。
2. 与最优主指标相差 1% 以内时：更大的 `mean_relative_gap`（检索更有区分度）。
3. 仍并列：更少时间步，然后 scale 更接近 0.75。

辅助诊断（不单独定胜负）：与 `t10` 的获胜一致率 / Kendall τ、相邻 scale 的获胜翻转率、耗时与显存。
