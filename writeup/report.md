# BMI/CS 771 Fall 2026 — Homework 3 Report
## Image Generation with Diffusion and Flow Matching Models

**Team Members:** Ashvin Sehgal, Akshat Singhal, Shubhangi Katariyar  
**Department of Computer Sciences & Biostatistics**, University of Wisconsin–Madison  
**Date:** November 2026  

---

## 1. Prediction Networks: U-Net and Vision Transformer (2 points)

Both DDPM and Flow Matching (FM) need a neural network $f_\theta(x, c, t)$. It takes a noisy image or latent $x$, a class label $c \in \{0, \dots, C-1\}$ and a time $t$ (discrete or continuous). In DDPM the network predicts the noise that was added. In flow matching it predicts the velocity along a straight path from noise to data. We implemented and compared two networks: a convolutional U-Net with cross-attention, and a Vision Transformer (LightningDiT) with adaptive layer normalization.

### 1.1 U-Net Decoder (`libs/unet.py`)

For MNIST the U-Net uses a base width of 64 with multipliers (1, 2, 4), so the three levels have 64, 128 and 256 channels at 28×28, 14×14 and 7×7. It has about 7.46M trainable parameters.

**What we implemented.** The encoder was already given. It saves one feature map per level, right before downsampling. The decoder goes through these in reverse order. At each level it:

1. pops the last saved encoder feature and concatenates it with the current features along the channel dimension,
2. runs the residual block, which takes the time embedding,
3. runs the spatial transformer, if that level has one, which takes the class embedding,
4. upsamples by 2 (nearest neighbor followed by a 3×3 conv), except at the last level.

```python
for resblock, transformer, upsample in self.decoder:
    x = torch.cat([x, encoder_output.pop()], dim=1)
    x = resblock(x, t)
    if transformer:
        x = transformer(x, c)
    if upsample:
        x = upsample(x)
```

Because of the concatenation, each decoder residual block takes twice as many input channels. The skip connections matter because downsampling throws away fine detail, and predicting noise needs that detail at full resolution.

**How time gets in.** The timestep goes through a sinusoidal embedding and a small two-layer MLP. Every residual block projects this vector to its own number of channels and adds it to the feature map, after the first convolution and before the second group norm. This shifts each channel by the same amount at every position. So every residual block knows how noisy its input is.

**How the class gets in.** The label goes through an embedding table and a two-layer projection, giving a single context vector. The spatial transformers use it as the key and value in cross-attention, with image features as queries. Since there is only one context token, the attention weight on it is always 1, so in practice every position receives the same projected class vector. Attention levels are the two higher resolutions plus the middle block. During training the label is dropped 10% of the time, which is what classifier-free guidance needs later.

### 1.2 Vision Transformer Forward Pass (`libs/vit.py`, LightningDiT)

The second network is a Diffusion Transformer [Peebles & Xie, ICCV 2023] with a few changes that come with the starter code. With the MNIST settings (8 blocks, width 192, 4 heads, patch size 2) it has about 5.50M trainable parameters. The MiniImageNet config uses 12 blocks and width 288, which is about 18.35M parameters.

- **Patches:** a strided convolution (`x_embedder`) turns the input into tokens $Z \in \mathbb{R}^{B \times T \times D}$ with $T = (H/p)(W/p)$ and $p = 2$. That is 196 tokens for MNIST and 64 for the MiniImageNet latents.
- **Position embeddings:** `pos_embed` is a **fixed** 2D sinusoidal embedding, stored as a buffer and not trained. Half of the channels encode the column and half encode the row. It is added to the tokens once, before the first block.
- **Rotary embeddings:** each attention layer also applies 2D rotary position embeddings (RoPE) to the queries and keys. Unlike `pos_embed`, the RoPE frequencies are **learnable**.
- **Block design:** the blocks use RMSNorm, RMSNorm on queries and keys (QK-norm), and a SwiGLU feed-forward layer.
- **Time and class:** the two embeddings are summed, $c = t_{\text{emb}} + y_{\text{emb}}$. Each block uses $c$ to predict a shift, scale and gate for both attention and the feed-forward layer (adaLN-Zero). These modulation layers start at zero, so every block starts as the identity.

```python
c = t + y
for block in self.blocks:
    x = block(x, c)
x = self.final_layer(x, c)
x = self.unpatchify(x)
```

The final layer applies one more shift and scale from $c$ and maps each token to $p^2 \cdot C_{\text{latent or image}}$ values. `unpatchify` puts these back into shape $(B, C, H, W)$.

---

## 2. Denoising Diffusion Probabilistic Models (DDPM) (3 points)

### 2.1 Forward process

DDPM [Ho et al., 2020] slowly adds Gaussian noise to an image over $T$ steps:
$$q(x_t \mid x_{t-1}) = \mathcal{N}\left(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right).$$
With $\alpha_t = 1-\beta_t$ and $\bar\alpha_t = \prod_{s \le t}\alpha_s$, the Gaussians combine, so we can jump to any step directly:
$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).$$
This is what `q_sample` does. On MNIST we use $T=500$ and a linear schedule from $\beta = 10^{-4}$ to $0.02$.

### 2.2 Simplified loss (`compute_loss`)

The variational bound compares the learned reverse step with the true posterior $q(x_{t-1}\mid x_t, x_0)$. Both are Gaussians, so each term is a weighted squared distance between their means, which can be rewritten as an error on the noise. Ho et al. drop the weights, which gives
$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon}\,\|\epsilon - \epsilon_\theta(x_t, c, t)\|^2.$$

For each image in the batch we pick $t$ uniformly from $\{0, \dots, T-1\}$ (indices start at 0 in the code), sample $\epsilon$, build $x_t$ with `q_sample`, and take the mean squared error between $\epsilon$ and the network output (Algorithm 1).

### 2.3 Reverse step and sampling (`p_sample`, `generate`)

The true posterior mean depends on $x_0$, which we don't have while sampling. Solving the forward equation for $x_0$ and replacing $\epsilon$ with the prediction gives Equation 11:
$$\mu_\theta(x_t, c, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, c, t)\right).$$
`p_sample` computes this mean and then adds $\sqrt{\tilde\beta_t}\,z$, where $\tilde\beta_t = \beta_t (1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$ is the posterior variance and $z \sim \mathcal{N}(0, I)$. At the last step ($t=0$) it returns only the mean.

`generate` follows Algorithm 2. It starts from pure Gaussian noise and calls `p_sample` for $t = T-1$ down to $0$. The result is clipped to $[-1, 1]$ and rescaled to $[0, 1]$. Sampling one batch therefore takes 500 network evaluations.

### 2.4 MNIST experiments

Both backbones were trained for 30 epochs with the provided configs (batch size 64, Adam, learning rate $10^{-4}$ with 1 epoch of warmup, EMA decay 0.9996). Samples come from the EMA model.

| Backbone | Parameters | Loss at ~epoch 5 | Final loss | GPU (CHTC) | Wall time |
|---|:---:|:---:|:---:|:---:|:---:|
| U-Net | 7.46M | 0.046 | **0.033** | NVIDIA L40S | ~27 min |
| ViT | 5.50M | 0.049 | **0.036** | NVIDIA H200 | ~18 min |

Loss values are the running average printed by `train.py`. Wall time includes the periodic sampling. The two jobs landed on different GPUs, so the times should not be used to compare the backbones.

![DDPM training loss](figures/ddpm_loss.png)

*Figure: DDPM training loss on MNIST. The curve is a running average over all iterations so far, so it lags behind the current loss.*

| U-Net (epoch 30) | ViT (epoch 30) |
|:---:|:---:|
| ![U-Net samples](figures/ddpm_unet_samples.png) | ![ViT samples](figures/ddpm_vit_samples.png) |

*Each column is one class, 0 to 9.*

**Training behavior.** Both losses fall quickly in the first couple of epochs and then improve slowly. The ViT loss is lower for about the first 3 epochs, after which the U-Net passes it and stays ahead. After 5 epochs the U-Net grid already has digit-like shapes, although they are noisy and often the wrong class. The ViT grid at the same point is still mostly noise. Part of this is the EMA model lagging behind the trained weights early on, but that applies to both.

**Final quality.** By epoch 30 both models produce clear digits on a clean background, mostly matching the requested class, with visible variation in slant and stroke width. Looking at the grids, the ViT has a few more broken or ambiguous digits than the U-Net.

**Why the U-Net does a bit better here.** Convolutions assume that nearby pixels are related, and the skip connections carry fine detail straight to the output. The ViT has to learn more of this from data, using 2×2 patches. The U-Net also has about 1.36 times as many parameters, so this is not a size-matched comparison. We also did not compute FID on MNIST, so the quality comparison is based on visual inspection and one training run each.

---

## 3. Flow Matching and Rectified Flow (3 points)

### 3.1 Mathematical Principles & Straight Probability Paths

Rectified Flow (Liu et al., 2023; Lipman et al., 2024) generates data by solving an ordinary differential equation (ODE). There is no diffusion process with random noise along the way. It connects Gaussian noise $z \sim \mathcal{N}(0, I)$ at $t = 0$ to a data sample $x_{\text{data}}$ at $t = 1$ with a straight line:
$$x_t = (1 - t) z + t x_{\text{data}}, \quad t \in [0, 1]$$
Taking the derivative with respect to $t$ gives the velocity along this line:
$$u_t(x_t) = \frac{d x_t}{d t} = x_{\text{data}} - z$$
For a given pair of noise and image, this velocity is the same at every $t$. This makes the regression target very simple.

### 3.2 Regression Objective & Forward Euler ODE Sampling

The network $v_\theta(x_t, c, t)$ is trained to predict this velocity with a mean squared error loss:
$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0, 1],\, z \sim \mathcal{N}(0, I),\, x_{\text{data}}}\left[\left\|v_\theta(x_t, c, t) - (x_{\text{data}} - z)\right\|_2^2\right]$$
In `libs/fm.py`:
- In `compute_loss`, we draw $t \sim \mathcal{U}[0, 1]$ for each image in the batch. If `use_vae=True`, the images are first encoded with `self.vae.encode(x_start)`, without gradients. We then build $x_t$ and the target velocity $x_{\text{data}} - z$, and take the MSE between the target and the network output.
- We sample $t$ uniformly because it is the basic choice for rectified flow and puts the same weight on every part of the path. Other distributions, for example ones that favor middle times (Esser et al., 2024), change which parts get more training. We did not try them.
- In `generate`, we solve $\frac{dy(t)}{dt} = v_\theta(y(t), c, t)$ from $t = 0$ to $t = 1$ with the **forward Euler method**, using $N = 10$ steps of size $\Delta t = 1/N$:
  $$y(t + \Delta t) \approx y(t) + \Delta t \cdot v_\theta(y(t), c, t)$$
  We start from Gaussian noise $y(0) \sim \mathcal{N}(0, I)$, so each sample needs only **10 network evaluations**. When `use_vae=True`, the final latents are decoded with `self.vae.decode` and clamped to $[0, 1]$.

---

### 3.3 DDPM vs. Flow Matching on MNIST

| | DDPM | Rectified Flow |
|---|---|---|
| Network predicts | added noise $\epsilon$ | velocity $x_{\text{data}} - z$ |
| Time | discrete, 500 steps | continuous in $[0, 1]$ |
| Sampler | stochastic, fresh noise at each step | deterministic Euler ODE |
| Network evaluations per sample batch | 500 | 10 |

With the same network, each call costs about the same for both methods, so flow matching should sample roughly 50 times faster. We measure this at the end of this section. The two methods have different training targets, so their loss values can't be compared directly.

**ViT with flow matching: training and samples.**
- **Model:** LightningDiT with 8 blocks, width 192, 4 heads and patch size 2 (about 44MB of weights).
- **Training:** 30 epochs (28,125 iterations, batch size 64). The velocity MSE loss was `0.786` at iteration 100 and went down smoothly to `0.159` at the end (moving average `0.177`).
- **Samples over time:** at epoch 4 (`sample-4.png`) the samples are still mostly noise, with no clear digit shapes. By epoch 14 (`sample-14.png`) the classes 0 to 9 are clearly different from each other. At epoch 29 (`sample-29.png`) the digits are sharp and clean, and digits of the same class still vary a lot.

**ViT backbone: DDPM vs. FM.** Both runs use the same ViT, batch size, number of epochs and EMA decay, so the main differences are the loss and the sampler.

| DDPM ViT, epoch 30 (500 steps) | FM ViT, epoch 30 (10 steps) |
|:---:|:---:|
| ![DDPM ViT samples](figures/ddpm_vit_samples.png) | ![FM ViT samples](figures/fm_vit_samples.png) |

*Each column is one class, 0 to 9.*

- **Early training:** at epoch 5 neither model produces readable digits. By epoch 10 most FM samples already look like the requested digit, although the background is grainy, while many DDPM samples are still malformed or the wrong class. DDPM is still behind at epoch 15.
- **Final quality:** by epoch 30 the two grids are close. Both give clear, mostly class-correct digits, and both have a few broken or ambiguous ones. We can't pick a clear winner by eye.
- **Cost:** FM gets this quality with 10 network evaluations instead of 500.
- **Limits:** this is a visual comparison of one run per method, with no FID. The two runs were trained on different machines, so we don't compare their training times.

**U-Net backbone.** The U-Net FM run used the same settings (30 epochs, 28,140 iterations, batch size 64, learning rate $10^{-4}$, EMA decay 0.9996) on one NVIDIA L4 (GCP), and took 67 minutes including the periodic sampling. The last logged loss is 0.163, with a running average of 0.165. Files are in `results/mnist_fm_unet_gcp/`.

![FM training loss on MNIST](figures/fm_mnist_loss.png)

*Figure: flow matching loss on MNIST for both backbones. Faint lines are the values logged every 100 iterations; solid lines average the last 5 of them.*

| | U-Net | ViT |
|---|:---:|:---:|
| Parameters | 7.46M | 5.50M |
| Last logged loss | 0.163 | 0.159 |
| Running average at the end | 0.165 | 0.177 |

**FM: U-Net vs. ViT.** The U-Net loss drops faster in the first few epochs. After about epoch 8 the two curves overlap and end at nearly the same value. The ViT's higher running average comes from its slower start, not from a worse final model.

| FM U-Net, epoch 30 | FM ViT, epoch 30 |
|:---:|:---:|
| ![FM U-Net samples](figures/fm_unet_samples.png) | ![FM ViT samples](figures/fm_vit_samples.png) |

*Each column is one class, 0 to 9.*

Both grids show clear, class-correct digits. The U-Net's digits are a bit thicker and more uniform. The ViT's vary more in stroke and slant, and it has slightly more broken shapes. As with DDPM, the U-Net has about 1.36 times as many parameters, so the comparison is not size-matched.

**U-Net backbone: DDPM vs. FM.**

| DDPM U-Net, epoch 30 (500 steps) | FM U-Net, epoch 30 (10 steps) |
|:---:|:---:|
| ![DDPM U-Net samples](figures/ddpm_unet_samples.png) | ![FM U-Net samples](figures/fm_unet_samples.png) |

The two grids are of similar quality. Each has a few malformed or wrong-class digits (for example in the first row of the DDPM grid, and among the 7s and 8s of the FM grid). Neither is clearly better by eye.

**Measured sampling time.** We timed one batch of 100 images (10 per class) with each final MNIST model, on the same machine (Apple M4 GPU, PyTorch MPS backend), after a warm-up. Results are in `results/sampling_time.txt`.

| Backbone | DDPM (500 steps) | FM (10 steps) | Speed-up |
|---|:---:|:---:|:---:|
| U-Net | 169.9 s | 3.7 s | 46× |
| ViT | 243.8 s | 5.2 s | 47× |

The speed-up is close to the 50× we expected from the step counts. It is a little lower because each call also has fixed per-step costs. On this machine the ViT is about 1.4 times slower per step than the U-Net, even though it has fewer parameters. It runs attention over 196 tokens in each of its 8 blocks, while most of the U-Net's work is convolutions. For MiniImageNet, the U-Net FM model takes 1.9 s per 100 images without guidance and 3.1 s with guidance (scale 2.5), on the same machine.

---

## 4. Latent Diffusion and Flow Matching on MiniImageNet (4 points)

### 4.1 Latent Space Modeling with TAESD
Training directly on $128 \times 128$ RGB images takes a lot of compute and memory. So we use a pretrained Tiny AutoEncoder for Stable Diffusion (**TAESD**) and train on its latents:
- **Compression:** a $3 \times 128 \times 128$ image becomes a $4 \times 16 \times 16$ latent. Each side is 8× smaller, and there are $48\times$ fewer values.
- **In the code:** `compute_loss` encodes the images without gradients, $z_0 = \text{self.vae.encode}(x_{\text{data}})$, and flow matching runs entirely on latents. `generate` decodes the sampled latents $z_1$ back to images with $\hat{x} = \text{self.vae.decode}(z_1)$ and clips them to $[0, 1]$.
- **DDPM:** `libs/ddpm.py` uses the same two hooks. `compute_loss` encodes the clean images before `q_sample` adds noise, and `generate` runs all reverse steps on latents and decodes the result at the end. In both models the constructor sets the network's input shape to the latent shape ($4 \times 16 \times 16$) instead of the image shape, and freezes the autoencoder.
- **How this differs from pixel space:** the network never sees pixels. It models a distribution over latents, and the frozen decoder turns samples back into images, so the decoder's quality limits how sharp samples can be. With `use_vae` on, the data loader gives images in $[0, 1]$ (the range TAESD expects) instead of $[-1, 1]$.

### 4.2 MiniImageNet Latent FM Results

| Model | Parameters | Latent size | Epochs (config) | Euler steps | Training time | Final loss (running avg.) | FID, no guidance (lower is better) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Latent FM + U-Net | 16.77M | $4 \times 16 \times 16$ | 80 | 10 | ~124 min (NVIDIA L4) | 0.850 (0.892) | 118.83 |
| Latent FM + ViT | 18.35M | $4 \times 16 \times 16$ | 80 | 10 | ~79 min (NVIDIA L40S) | 0.858 (0.886) | **116.02** |

**ViT run.** Trained for 80 epochs (62,500 logged iterations, batch size 64, Adam, learning rate $2 \times 10^{-4}$ with 1 epoch of warmup, EMA decay 0.9996) on CHTC. Wall time is about 79 minutes including the periodic sampling. We set `TORCH_COMPILE_DISABLE=1`, because the autoencoder's `torch.compile` call needs a C compiler that the training container did not have. Files are in `results/miniimagenet_fm_vit_20261126_022239/`.

![MiniImageNet ViT loss](figures/mini_vit_loss.png)

| Around epoch | 1 | 10 | 20 | 40 | 80 |
|---|:---:|:---:|:---:|:---:|:---:|
| Mean logged loss nearby | 0.998 | 0.900 | 0.891 | 0.873 | 0.863 |

The loss drops quickly in the first few epochs and then goes down very slowly, with a lot of noise from one logged value to the next. The final running average printed by `train.py` is 0.886.

*Epoch 5:*

![ViT samples at epoch 5](figures/mini_vit_samples_epoch5.png)

*Epoch 80:*

![ViT samples at epoch 80](figures/mini_vit_samples.png)

*EMA samples with 10 Euler steps. Columns are the first 10 of the 100 classes.*

At epoch 5 the samples are only blurry color patches. By epoch 80 they have realistic colors and textures, and many have a clear foreground against a background. Most objects are still not recognizable, shapes are often distorted, and from this grid it is hard to tell that samples in one column share a class. The loss changes little late in training even though the samples keep sharpening, so the loss alone is not a good measure of quality. Without guidance, the final EMA model has an FID of 116.02.

**U-Net run.** Same settings as the ViT run (80 epochs, 62,500 iterations, batch size 64, learning rate $2 \times 10^{-4}$, EMA decay 0.9996), trained on one NVIDIA L4 GPU on Google Cloud. Wall time was about 124 minutes including the periodic sampling. Unlike the CHTC run, the autoencoder's `torch.compile` was left on. Files are in `results/miniimagenet_fm_unet_gcp/`.

![MiniImageNet loss, both backbones](figures/mini_fm_loss.png)

*Figure: latent FM loss on MiniImageNet for both backbones. Faint lines are the values logged every 100 iterations; solid lines average the last 20 of them.*

| Around epoch | 1 | 10 | 20 | 40 | 80 |
|---|:---:|:---:|:---:|:---:|:---:|
| U-Net, mean logged loss nearby | 0.985 | 0.911 | 0.895 | 0.891 | 0.871 |
| ViT, mean logged loss nearby | 0.998 | 0.900 | 0.891 | 0.873 | 0.863 |

The two loss curves are close for the whole run. From about epoch 20 the ViT is slightly lower, by about 0.01.

*U-Net, epoch 4:*

![U-Net samples at epoch 4](figures/mini_unet_samples_epoch4.png)

*U-Net, epoch 80:*

![U-Net samples at epoch 80](figures/mini_unet_samples.png)

*EMA samples with 10 Euler steps. Columns are the first 10 of the 100 classes. Early grids were saved every 2 epochs for this run, so the closest early grid is from epoch 4.*

At epoch 4 the U-Net samples look like a collage of small sharp fragments rather than the ViT's blurry color patches. By epoch 80 they look much like the ViT's: realistic colors and textures, some birds and animals that can be recognized (for example in the first two columns), but most objects are distorted. The final U-Net FID without guidance is 118.83.

**U-Net vs. ViT on MiniImageNet.**

- **Quality:** the ViT is slightly better on FID (116.0 vs. 118.8 without guidance), and stays ahead at every guidance scale (Section 5). A gap of about 3 FID from one run each with 5,000 samples is small, so we read this as "similar, with a slight edge to the ViT". This is the reverse of MNIST, where the U-Net looked slightly better. One possible reason, which we did not test: on $4 \times 16 \times 16$ latents a patch size of 2 gives only 64 tokens, so the ViT's global attention is cheap, and the U-Net's local convolutional prior may help less because each latent position already summarizes an $8 \times 8$ pixel patch.
- **Size:** the two models are close (16.77M vs. 18.35M parameters).
- **Compute:** the runs used different GPUs, so wall times cannot be compared directly. Per training iteration the U-Net took about 0.12 s on the L4 and the ViT about 0.08 s on the L40S, which is a faster GPU. For sampling, the U-Net takes 1.9 s per 100 images on an Apple M4 (Section 3.3). We did not time the MiniImageNet ViT, because its checkpoint was not on that machine.

**FID setup.** We used `eval.py` with 50 generated images per class (5,000 in total) and 10 Euler steps, compared against the 5,000 MiniImageNet test images. Guidance was turned off for this baseline (`test_cfg.cfg: False`). Images were generated on an Apple M4 GPU for the ViT, and on the L4 GPU used for training for the U-Net. In both cases the Inception features are computed on the CPU, because the FID code sets that device. Each score comes from a single run. Configs and logs are in `results/fid_miniimagenet_fm_vit/` and `results/miniimagenet_fm_unet_gcp/eval_results/`, and the U-Net eval configs are in `code/configs/eval/`.

---

## 5. Bonus: Classifier-Free Guidance (CFG) (+2 points)

### 5.1 Formulation & Implementation
Classifier-Free Guidance (Ho & Salimans, 2022) makes samples match their class better, at the cost of less variety:
$$\tilde{v}_\theta(x_t, c, t) = v_\theta(x_t, \emptyset, t) + s \cdot \left(v_\theta(x_t, c, t) - v_\theta(x_t, \emptyset, t)\right)$$
where $s \ge 1.0$ is the guidance scale and $\emptyset$ is the extra "no class" label. The model can predict without a class because 10% of the labels are dropped during training.

**In the code.** The label embedding table has one extra entry, at index $C$, for "no class". Label dropout is switched off while sampling.

- **Flow matching** (`libs/fm.py`): at each Euler step with $t$ at or after `cfg_start_t`, `generate` runs the network twice, once with the class label and once with the "no class" label. It combines the two velocities with the formula above and uses the result for the step. Earlier steps, or $s = 1$, use a single conditional pass.
- **DDPM** (`libs/ddpm.py`): `p_sample` applies the same formula to the predicted noise before computing the mean in Equation 11. Here `cfg_start_t` is the fraction of reverse steps already done. We did not run guidance experiments with DDPM; all results below use flow matching.

### 5.2 Qualitative & Quantitative Evaluation

We tested guidance on both final models from Section 4.2, without any retraining. All settings are the same as in the FID setup there. Guidance is applied for $t \ge 0.1$, which is 9 of the 10 Euler steps.

| Guidance scale $s$ | ViT FID | ViT change | U-Net FID | U-Net change | Network evaluations per image |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1.0 (no guidance, baseline) | 116.02 | - | 118.83 | - | 10 |
| 1.5 | 97.31 | -16% | 101.35 | -15% | 19 |
| 2.5 | 72.59 | -37% | 79.88 | -33% | 19 |
| 4.0 | **57.28** | -51% | **66.54** | -44% | 19 |

*FID, lower is better.*

Guidance helps both backbones by a similar amount at small scales. At larger scales the ViT gains more, so the gap between them grows from about 3 FID without guidance to about 9 at scale 4.0.

**ViT grids.** The grids below use classes 0 to 9 (one per column) and start from the same noise, so only the guidance scale changes.

*No guidance:*

![No guidance](figures/cfg_vit_s1.0.png)

*Scale 2.5:*

![Guidance scale 2.5](figures/cfg_vit_s2.5.png)

*Scale 4.0:*

![Guidance scale 4.0](figures/cfg_vit_s4.0.png)

**U-Net grids.** Same layout, made the same way (fixed noise, only the scale changes).

*No guidance:*

![U-Net, no guidance](figures/cfg_unet_s1.0.png)

*Scale 2.5:*

![U-Net, guidance scale 2.5](figures/cfg_unet_s2.5.png)

*Scale 4.0:*

![U-Net, guidance scale 4.0](figures/cfg_unet_s4.0.png)

The U-Net grids show the same pattern. Without guidance, few columns look like one class. At scale 4.0 several do: orange-brown birds in the first column, green leaves or lizards in the fourth, toucans in the sixth, and blue underwater scenes in the eighth. The fixed noise keeps each image's layout, and guidance mostly sharpens the object and pushes colors toward the class.

For both backbones:

- **Image quality:** guided samples have sharper objects, cleaner backgrounds and stronger colors. Many are still distorted, even at scale 4.0.
- **Match to the requested class:** this improves the most. Without guidance it is hard to tell that a column shares a class. At scale 4.0 several columns clearly do, for example the red-headed birds in the first column and the toucan-like birds in the sixth of the ViT grid.
- **Diversity:** samples within a column become more alike as the scale grows, with repeated colors, backgrounds and layouts.
- **Trade-off:** FID improved at every scale we tried and was still falling at 4.0, so we have not found the best scale. Larger values may lose too much diversity. The cost is almost twice as many network evaluations; on the M4 GPU, generation speed at scale 2.5 dropped from about 35 to 19 images per second.
- **Limits:** one random run per setting and 5,000 samples, so small FID differences should not be over-read.

---

## 6. Team Contributions & Package Declarations

### Team Contributions

- **Shubhangi Katariyar:**
  - Implemented `LightningDiT.forward` in `libs/vit.py` (patch projection, adaLN-Zero time/class modulation, transformer blocks, and unpatchify).
  - Implemented Flow Matching loss (`compute_loss`) and forward Euler ODE integration (`generate`) in `libs/fm.py`.
  - Implemented the TAESD latent hooks (`use_vae`) in `libs/ddpm.py` and `libs/fm.py`, and classifier-free guidance sampling in `libs/fm.py`.
  - Ran the full 30-epoch MNIST FM (ViT) training (loss $0.159$).
  - Wrote the report sections on Vision Transformer architecture and Flow Matching derivation.
- **Ashvin Sehgal:**
  - Implemented U-Net decoder reverse pass in `libs/unet.py` (residual blocks, cross-attention transformers, and skip concatenations).
  - Implemented DDPM loss (`compute_loss`), reverse step (`p_sample`), and reverse sampling loop (`generate`) in `libs/ddpm.py`, including classifier-free guidance for DDPM sampling.
  - Set up the CHTC HTCondor scripts and ran the full 30-epoch MNIST DDPM runs with U-Net and ViT (final running-average loss $0.033$ and $0.036$), the 80-epoch MiniImageNet latent FM run with ViT, and its FID and guidance scale evaluation.
  - Wrote the report sections on U-Net architecture, DDPM derivation, and DDPM vs. FM comparative analysis.
- **Akshat Singhal:**
  - Set up Google Cloud training (L4 GPU VM, resumable training scripts in `gcp/`) and ran the 30-epoch MNIST FM run with the U-Net (loss $0.163$) and the 80-epoch MiniImageNet latent FM run with the U-Net (loss $0.850$).
  - Ran the U-Net FID evaluation without guidance and at guidance scales 1.5, 2.5 and 4.0 (eval configs in `code/configs/eval/`).
  - Made the U-Net figures (`writeup/make_unet_figures.py`: loss curves, sample and guidance grids, sampling-time measurement) and wrote the U-Net results, backbone comparisons and guidance comparison in Sections 3.3, 4 and 5.
  - Coordinated repository branching rules and code reviews.

### Additional Packages
We only used standard open-source Python packages:
`torch`, `torchvision`, `numpy`, `PyYAML`, `scipy`, `tensorboard`, `tqdm`, `Pillow`, `datasets`, and `matplotlib` (for the loss plot).
