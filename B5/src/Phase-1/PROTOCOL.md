# B5 阶段一冻结协议：Few-shot LoRA Fine-Tune

本文件冻结阶段一训练口径。阶段二只读取本阶段写出的 `train_manifest.json` 与 step-150 权重，不得回写训练超参或凭 Test/GT 挑选 checkpoint。

## 1. 任务

对每个目标类别 Fold \(k\)：

- 只使用该类 `few_shot_support` 的 5 对图文。
- 在 SDXL 底模上**随机初始化**一条新的 UNet LoRA（A 高斯、B 全零）。
- 学习率 \(1\times 10^{-4}\)，AdamW，**150** 个 optimizer step（batch=1，accumulation=1）。
- 导出 Kohya SDXL 格式 `{Class}-fewshot-b5-000150.safetensors`。
- **不加载** `expert_bank_lora/*.safetensors`（manifest.json 只读 `class_name` 与架构字段）。
- Test Prompts 与 Ground Truth **不进入训练**；只把文件清单哈希写入数据指纹。

## 2. Support 预处理

目标画布固定 **1024 × 512**，不缩放：

1. RGBA 铺到白色底后转 RGB。
2. 高度 > 512：垂直居中裁剪；高度 < 512：上下白边填充。
3. 宽度 > 1024：水平居中裁剪；宽度 < 1024：左右白边填充。奇数像素余量放在右/下侧。

VAE 在 FP32 下用 `latent_dist.mode()` 取确定性 latent，再按模型 `scaling_factor` / `shift_factor` 缩放。处理后 latent 形状为 `[1, 4, 64, 128]`。每折开始时缓存 5 个 latent，随后卸载 VAE。

## 3. 文本条件

Support `.txt` 全文，类别触发词置于最前、英文逗号分隔；若原文已以该触发词开头则不重复。

复用 v3 的 CLIP 长文本分块：75 个内容 token 一块，BOS/EOS 后长度为 77，沿 token 维拼接，不截断。训练 **不使用** CFG 与负向提示词。

SDXL `add_time_ids`：

```text
[width, height, 0, 0, width, height] = [1024, 512, 0, 0, 1024, 512]
```

文本条件同样在折开始时缓存；随后可卸载两个 Text Encoder，训练只保留 UNet + LoRA。

## 4. 调度器、噪声与损失

- 调度器：`EulerDiscreteScheduler`，`timestep_spacing=trailing`，`use_karras_sigmas=False`，`steps_offset=0`。
- 训练前执行 `set_timesteps(1000)`，使用完整训练离散表。
- 每 step 从该离散表均匀采样一个 \(t\)。
- Euler 一致的加噪与 UNet 输入缩放（与 B4 检索同一套 sigma 约定）：

```text
sigma = sigma_of(t)
z_t   = z_0 + epsilon * sigma
z_in  = z_t / sqrt(sigma^2 + 1)
epsilon_hat = UNet(z_in, t, c; base + new LoRA)
loss        = mean((epsilon_hat - epsilon)^2)   # FP32 reduction
```

第 \(s\) 步（1-indexed）使用 Support 下标 \(j=(s-1)\bmod 5\)。噪声与时间步由 `seed + s * 1000003 + j` 派生的 CPU `torch.Generator` 采样。

## 5. LoRA

- 格式：Kohya SDXL / `networks.lora`，仅 UNet。
- Rank / Alpha：64 / 32。
- 目标模块：`proj_in, proj_out, attn1_to_{q,k,v,out_0}, attn2_to_{q,k,v,out_0}, ff_net_0_proj, ff_net_2`。
- 覆盖 `input_blocks[4..8]`、`middle_block[1]`、`output_blocks[0..5]` 中实际存在的 Attention（SDXL 无 `input_blocks_6` transformer）。期望 **722** 个模块。
- 初始化：A ~ N(0, (1/rank)²)，B = 0。禁止用专家库任何权重做 init / merge / distill。
- Dropout = 0。
- 导出 `.safetensors` 供阶段二 v3 脚本加载；推理默认 scale=1.0。

## 6. 优化与失败门槛

- AdamW：`β1=0.9, β2=0.999, eps=1e-8, weight_decay=0.01`，只优化 LoRA 参数。
- 常数学习率 1e-4，无 cosine / 无 warmup。
- Gradient checkpointing **开启**。禁止 CPU offload / sequential offload / 8-bit Adam。
- `max_grad_norm=1.0`。非有限梯度：该 step 跳过更新；连续 3 次则该折 `train_failed`。
- NaN/Inf loss、OOM、缺图缺 caption：该折失败，不得改 batch/offload 后当作正式结果，不得用 B2 专家顶替。
- 固定跑满 150 step。正式权重只能是 step 150。每 10 step 及 step 150 各存一次 checkpoint，不得凭 Test/GT 挑选。

## 7. 随机种子

```text
seed = 20261108 + class_id
```

`class_id` 取 `manifest.json` 的 1–20。同时 seed Python / NumPy / Torch / CUDA。折与折之间不共享 LoRA 权重、优化器状态或 RNG。

## 8. 产物

```text
{output_root}/train_{version}/
  config.yaml
  environment.json
  data_inventory.json
  train_summary.csv
  logs/phase1.log
  fold_{ClassName}/
    {ClassName}-fewshot-b5-000150.safetensors
    checkpoints/step_000010.safetensors ... step_000150.safetensors
    train_log.csv
    train_manifest.json
    run_config.yaml
    input_manifest.json
    environment.json
    logs/fold.log
```

`train_log.csv` 每 step 一行：`step, support_index, timestep, loss, lr, grad_norm, peak_vram_gb, step_time_sec`。
