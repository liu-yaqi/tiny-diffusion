
# tinyDiffusion

本项目是 **Flow Matching（Rectified Flow）** 的轻量级实验复现仓库，用来理解 SD3 背后的核心生成范式：基于流的条件生成、DiT 架构、Classifier-Free Guidance（CFG）以及 VAE 隐空间建模。

当前以 MNIST 数字生成为基准，同时提供 **Pixel 空间** 和 **Latent 空间** 两条对照实验链路，对比两种建模方式的收敛速度、生成效果与采样特性。代码主框架参考 MIT 课程 [Introduction to Flow Matching and Diffusion Models](https://diffusion.csail.mit.edu/2026/index.html) 的练习框架。

后续计划👉多模态条件输入，接入文本编码器，支持文生图、图生图条件；MM-DiT，扩展为多模态扩散 Transformer，实现文本与图像 token 的联合注意力。


## 1. DiT Flow（像素空间）
```bash
python -m trainer.train_dit
```

DiT 使用 **AdaLN（Adaptive Layer Normalization）+ Transformer** 结构：图像被切分为 patch，同时将时间步 t 和类别标签作为条件注入网络。训练目标为Conditional Flow Match Loss，并融入了 Classifier-Free Guidance (CFG) 训练逻辑。

**CFM (Conditional Flow Matching) Loss:**
```math
\mathcal{L}_{\text{CFM}}^{\text{CFG}}(\theta) = \mathbb{E}_{z,y\sim p_{\text{data}}(z,y), x_t\sim p(\cdot|z), t\sim \text{unif}} \left[ \| u_t^\theta(x|y) - u_t^{\text{target}}(x|z) \|^2 \right],\text{replace y=}\varnothing \text{ with prob }η
```

**Conditional Vector Field (高斯噪声路径的目标向量场):**
```math
u_t^{\text{target}}(x|z) = \left(\dot{\alpha}_t - \frac{\dot{\beta}_t}{\beta_t}\alpha_t\right)z + \frac{\dot{\beta}_t}{\beta_t}x
```
其中，$`z`$为目标图像，$`y`$为图像数字label，$`x_t`$为加噪图像，$`\alpha_t`$和$`\beta_t`$为路径scheduler系数，$`\dot{\alpha}_t`$和$`\dot{\beta}_t`$为对应导数。

**不同 Guidance Scale 的生成结果：**
![不同guidance生成结果](results/dit_step_009500_output.png)


## 2. VAE (变分自编码器)

```bash
python -m trainer.train_vae
```

VAE 的 Loss 包含 Reconstruction Loss (重构损失) 和 KL Prior Loss (先验 KL 损失)，均对所有维度求平均。

**VAE Loss:**
```math
\mathcal{L}_{\text{VAE}}(\phi, \theta) = \mathcal{L}_{\text{VAE-Recon}}(\phi, \theta) + \beta \mathcal{L}_{\text{VAE-Prior}}(\phi)
```
```math
\mathcal{L}_{\text{VAE}}(\phi, \theta) = \frac{1}{B} \sum_{i=1}^B \frac{1}{K} \sum_{i=1}^K \left[ \frac{1}{2\sigma_\theta^2} \| x - \mu_\theta(\mu_\phi(x) + \sigma_\phi(x)\epsilon) \|^2 + \frac{\beta}{2} \left( \sigma_\phi^2(x) - \log \sigma_\phi^2(x) - 1 + \mu_\phi^2(x) \right) \right]
```
其中，$`\phi`$ 为encoder参数，$`\theta`$ 为decoder参数。

**关于 `beta` 的消融实验对比**
*   **`beta = 5`**：KL 损失小，重构出的线条更锐利，但在隐空间做插值时，中间容易出现崩坏的奇怪符号。
*   **`beta = 10`**：KL 惩罚更强，插值过渡更平滑连续。为了保证后续 Latent DiT 采样的稳定性，**后续统一采用 `beta=10` 的训练结果**。

| `beta = 5` | `beta = 10` |
| :---: | :---: |
| ![beta=5](results/vae_interp_beta5.png) | ![beta=10](results/vae_interp_beta10.png) |


## 3. Latent DiT Flow (隐空间)

```bash
python -m trainer.train_latent_dit --vae_path vae.pt
```

使用 `beta=10` 的 VAE 隐空间（Latent Space）进行图像生成。将图片压缩至低维隐空间，极大降低了模型的学习复杂度。生成时，DiT 先在隐空间中采样，然后利用 VAE Decoder 解码回图像。**VAE 的表现决定了最终生成的质量上限。**
相比于直接在像素空间训练，Latent 空间因为 Token 数量骤减，整体训练速度提升了约 **1.5 倍**。

**不同 Guidance Scale 的生成结果：**
![不同guidance生成结果](results/latent_dit_step_009500_output.png)


**不同训练步数效果对比 (Latent DiT vs Pixel DiT)**

Pixel DiT初期边毛刺更多，训练时间内变成后变清晰锐利，Latent DiT初期边缘就比较平滑但是有轻微虚影。

<details>
<summary><b>训练 5000 步 </b></summary>
<br>

**Latent DiT**
![latent 5000](results/latent_dit_step_005000_output.png)

**Pixel DiT**
![dit 5000](results/dit_step_005000_output.png)

</details>

<details>
<summary><b>训练 2000 步 </b></summary>
<br>

**Latent DiT**
![latent 2000](results/latent_dit_step_002000_output.png)

**Pixel DiT**
![dit 2000](results/dit_step_002000_output.png)

</details>

<details>
<summary><b>训练 1000 步 </b></summary>
<br>

**Latent DiT**
![latent 1000](results/latent_dit_step_001000_output.png)

**Pixel DiT**
![dit 1000](results/dit_step_001000_output.png)

</details>

