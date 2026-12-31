# 生成模型笔记

备忘。

> [Hank Green](https://www.youtube.com/watch?v=oEV31MF4S8Q) 说学一个知识的时候可以假装自己就是它的发明者/发现者，然后自己理清楚自己是怎么发现这个东西的。本文力求达到这种效果。

学之前要先复习一下概率论，至少要知道什么是随机变量、概率分布、条件概率、联合概率、边缘概率、期望、方差等基本概念。

假设我们要训练一个能够生成 $256\times256$ RGB 图像的模型。

那么一张图片就可以表示为一个向量

$$
\boldsymbol{x} \in \mathbb{R}^{256\times256\times3} = \mathbb{R}^{196608}
$$

所有可能的图片一共有 $256^{196608}$ 张，包括猫、狗、风景以及各种毫无意义的随机噪声。

我们希望学习一个概率分布 $p_\theta(\boldsymbol{x})$，它给每一张可能的图片都分配一个概率。这个概率分布应该尽可能接近真实的图片分布。也就是说对于一张正常的图片它给出的概率应该较高，对于一张随机噪声图片它给出的概率应该较低。

为了区别于我们学习到的概率分布 $p_\theta(\boldsymbol{x})$，真实的图片分布记为 $p_{\text{data}}(\boldsymbol{x})$.

“**学习概率分布**”是一个非常宽泛的说法，可以是学习到一个显式的概率密度函数，也可以是学习任何足以刻画这个概率分布的数学对象。

比如我有一个输入是随机变量 $\boldsymbol{z}$，输出是对应的图片 $\boldsymbol{x}$ 的神经网络 $\theta$，可以表示为

$$
\begin{aligned}
\boldsymbol{z} &\sim p(\boldsymbol{z}) \\
\boldsymbol{x} &= G_\theta(\boldsymbol{z})
\end{aligned}
$$

那么 $\boldsymbol{x}$ 就自然具有了一个分布 $p_\theta(\boldsymbol{x})$，数学上称为推前分布（Pushforward Distribution）。

$$
p_\theta=(G_\theta)_\#p(\boldsymbol{z})
$$

采样足够多次 $\boldsymbol{z}$ 以及 $\boldsymbol{x}$ 我们就能获得 $p_\theta(\boldsymbol{x})$ 的信息。这就算是学习到了一个概率分布 $p_\theta(\boldsymbol{x})$.

<!-- truncate -->

训练 $\theta$ 的思路是**极大似然估计**：让生成器赋予真实数据 $\boldsymbol{x}_0$ 的概率 $p_\theta(\boldsymbol{x}_0)$ 尽可能大。定义 $\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)$ 为从训练数据中随机采样，训练目标就是最大化

$$\mathbb{E}_{\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)}[\log p_\theta(\boldsymbol{x}_0)]$$

不同的学习对象对应了不同的生成式 AI 技术路线。

| 学习的数学对象 | 数学表达 | 代表模型 |
|---|---|---|
| 概率密度函数 | $p(\boldsymbol{x})$ | 显式密度模型 |
| 条件概率分布 | $p(\boldsymbol{x}_i\mid \boldsymbol{x}_{<i})$ | GPT、PixelCNN |
| 从噪声到数据的映射 | $\boldsymbol{x}=G_\theta(\boldsymbol{z})$ | GAN |
| 隐变量到数据的条件分布 | $p_\theta(\boldsymbol{x}\mid \boldsymbol{z})$ | VAE |
| 能量函数 | $E_\theta(\boldsymbol{x})$ | Energy-Based Model |
| 对数概率密度的梯度 | $\nabla_{\boldsymbol{x}}\log p_t(\boldsymbol{x})$ | Score-based Diffusion (DDPM/DDIM) |
| 概率分布演化的速度场 | $\boldsymbol{v}_\theta(\boldsymbol{x},t)$ | Flow Matching |

下面具体介绍。

## VAE

从 VAE 开始。

VAE 引入了一个隐变量（latent variable）$\boldsymbol{z}$，并假设它服从标准正态分布：

$$
p(\boldsymbol{z})=\mathcal{N}(\boldsymbol{z};\boldsymbol{0},\mathbf{I})
$$

然后学习一个条件概率分布 $p_\theta(\boldsymbol{x}\mid\boldsymbol{z})$，称为 Decoder。在 VAE 里我们用最简单粗暴的做法，假设它是一个均值由 Decoder 网络输出、协方差矩阵为常数对角阵的高斯分布：

$$
p_\theta(\boldsymbol{x}\mid\boldsymbol{z}) = \mathcal{N}(\boldsymbol{x}; \hat{\boldsymbol{x}}_\theta(\boldsymbol{z}), \sigma^2 \mathbf{I})
$$

因此，生成一张图片只需要两步：

$$
\begin{aligned}
\boldsymbol{z}&\sim p(\boldsymbol{z})\\
\boldsymbol{x}&\sim p_\theta(\boldsymbol{x}\mid\boldsymbol{z})
\end{aligned}
$$

为了训练模型 $\theta$，我们需要计算似然，根据全概率公式

$$
p_\theta(\boldsymbol{x}) = \int p_\theta(\boldsymbol{x}\mid\boldsymbol{z})p(\boldsymbol{z}) d\boldsymbol{z}
$$

这个积分很难计算，因为 $\boldsymbol{z}$ 的维度非常高（一张图片的维度可能是 `256*256*3`，$\boldsymbol{z}$ 怎么也得有几十上百维），而且 $p_\theta(\boldsymbol{x}\mid\boldsymbol{z})$ 可能是一个复杂的神经网络。

不过我们可以考虑使用蒙特卡洛方法

$$
p_\theta(\boldsymbol{x}) \approx \frac{1}{N}\sum_{i=1}^{N} p_\theta(\boldsymbol{x}\mid\boldsymbol{z}_i), \quad \boldsymbol{z}_i \sim p(\boldsymbol{z})
$$

也就是随机采样很多 $\boldsymbol{z}_i$，计算他们分别生成这张图片的可能性，然后取平均。

但是这样做**效率很低**。

假设 $\boldsymbol{x}$ 是一张特定的橘猫照片。

我们从标准正态分布随机采样 $\boldsymbol{z}$，输入 Decoder：

- 第一个 $\boldsymbol{z}$ 倾向于生成汽车。
- 第二个 $\boldsymbol{z}$ 倾向于生成山水。
- 第三个 $\boldsymbol{z}$ 倾向于生成小狗。
- ……

绝大部分采样得到的 $\boldsymbol{z}$ 对这张橘猫照片的似然贡献都微乎其微。

于是我们自然会想到：

能不能优先采样那些更有可能生成这张橘猫照片的 $\boldsymbol{z}$？

现在我们反过来思考：**假设我们生成了一张图片 $\boldsymbol{x}$，但是忘记了当初采样得到的 $\boldsymbol{z}$，那么这个 $\boldsymbol{z}$ 可能是什么？**

由于不同的 $\boldsymbol{z}$ 都有可能生成同一张图片 $\boldsymbol{x}$，我们可以用一个条件概率分布来描述这些可能性，称为**后验分布（Posterior Distribution）**：

$$
p_\theta(\boldsymbol{z}\mid\boldsymbol{x})
=\frac{p_\theta(\boldsymbol{x}\mid\boldsymbol{z})p(\boldsymbol{z})}
{p_\theta(\boldsymbol{x})}
$$

它恰好正比于我们想计算的上面那个积分中的被积函数

$$
p_\theta(\boldsymbol{z}\mid\boldsymbol{x})
\propto
p_\theta(\boldsymbol{x}\mid\boldsymbol{z})p(\boldsymbol{z})
$$

在观察到 $\boldsymbol{x}$ 之前，我们对 $\boldsymbol{z}$ 的认识由先验分布 $p(\boldsymbol{z})$ 描述。在观察到 $\boldsymbol{x}$ 之后，我们可以利用这一额外信息更新对 $\boldsymbol{z}$ 的认识，得到后验分布 $p_\theta(\boldsymbol{z}\mid\boldsymbol{x})$。

注意，一旦先验分布 $p(\boldsymbol{z})$ 和 Decoder $\theta$ 确定，后验分布  $p_\theta(\boldsymbol{z}\mid\boldsymbol{x})$ 也就随之确定了。尽管我们没有显式地定义它，但它已经隐含在生成模型之中。

但是计算后验分布需要知道 $p_\theta(\boldsymbol{x})$，我们本就是要计算 $p_\theta(\boldsymbol{x})$，这下又循环回去了。

### 变分推断

为了近似这个难以计算的后验分布，VAE 使用了**变分推断**的方法：引入了另一个参数化的条件概率分布 $q_\phi(\boldsymbol{z}\mid\boldsymbol{x})$，称为 Encoder，用于近似后验分布。专门另取一个字母 $q$ 是为了强调它是真实后验分布 $p_\theta(\boldsymbol{z}\mid\boldsymbol{x})$ 的“替身”。

现在可以贯彻我们刚才说的“优先采样那些更有可能生成这张橘猫照片的 $\boldsymbol{z}$”的技巧。由于 $\log p_\theta(\boldsymbol{x})$ 中没有 $\boldsymbol{z}$，我们可以直接在外面套一层期望：

$$
\begin{aligned}
\log p_\theta(\boldsymbol{x})
&= \mathbb{E}_{\boldsymbol{z}\sim q_\phi(\boldsymbol{z}\mid\boldsymbol{x})}
\left[\log p_\theta(\boldsymbol{x}) \right] \\
&= \mathbb{E}_{\boldsymbol{z}\sim q_\phi(\boldsymbol{z}\mid\boldsymbol{x})}
\left[\log \frac{p_\theta(\boldsymbol{x},\boldsymbol{z})}{p_\theta(\boldsymbol{z}\mid\boldsymbol{x})} \right]
\end{aligned}
$$

直观理解一下：假如我们想计算橘猫照片 $\boldsymbol{x}$ 的似然 $p_\theta(\boldsymbol{x})$，现在我们只需要优先考虑更有可能得到橘猫照片的那些 $\boldsymbol{z}$，然后计算这些 $\boldsymbol{z}$ 对似然的贡献。

分子分母同乘 $q_\phi(\boldsymbol{z}\mid\boldsymbol{x})$，再拆开就会得到

$$
\begin{aligned}
\log p_\theta(\boldsymbol{x})
&= \mathbb{E}_{\boldsymbol{z}\sim q_\phi(\boldsymbol{z}\mid\boldsymbol{x})}
\left[\log \frac{p_\theta(\boldsymbol{x},\boldsymbol{z})}{q_\phi(\boldsymbol{z}\mid\boldsymbol{x})} \right]
+ \mathbb{E}_{\boldsymbol{z}\sim q_\phi(\boldsymbol{z}\mid\boldsymbol{x})}
\left[\log \frac{q_\phi(\boldsymbol{z}\mid\boldsymbol{x})}{p_\theta(\boldsymbol{z}\mid\boldsymbol{x})} \right] \\
&= \underbrace{\mathbb{E}_{\boldsymbol{z}\sim q_\phi(\boldsymbol{z}\mid\boldsymbol{x})}\left[\log \frac{p_\theta(\boldsymbol{x},\boldsymbol{z})}{q_\phi(\boldsymbol{z}\mid\boldsymbol{x})} \right]}_{\text{Evidence Lower Bound (ELBO)}}
+ D_{\mathrm{KL}}\left(q_\phi(\boldsymbol{z}\mid\boldsymbol{x}) \| p_\theta(\boldsymbol{z}\mid\boldsymbol{x})\right)
\end{aligned}
$$

可以看出当 $q_\phi(\boldsymbol{z}\mid\boldsymbol{x})$ 完美符合 $p_\theta(\boldsymbol{z}\mid\boldsymbol{x})$ 时，KL 散度为 0，ELBO 就等于 $\log p_\theta(\boldsymbol{x})$，也就是我们想要最大化的目标。实际上也确实如此，因为 ELBO 就只是把分母的 $p_\theta$ 换成了 $q_\phi$ 而已。

由于 KL 散度总是非负的，因此 ELBO 是 Evidence $\log p_\theta(\boldsymbol{x})$ 的下界。

$$
\mathrm{ELBO}(\theta,\phi;\boldsymbol{x})
=
\log p_\theta(\boldsymbol{x})
-
D_{\mathrm{KL}}(q_\phi(\boldsymbol{z}\mid\boldsymbol{x})\|p_\theta(\boldsymbol{z}\mid\boldsymbol{x}))
$$

移项后可以看出，当我们最大化 ELBO 时，要么是在增大似然，要么是在减小 KL 散度，也即让 Encoder 接近后验分布，这正是变分推断的目标。因此只需最大化 ELBO 就可以同时训练 Encoder 和 Decoder。

把 $p_\theta(\boldsymbol{x},\boldsymbol{z})$ 展开成 $p_\theta(\boldsymbol{x}\mid\boldsymbol{z})p(\boldsymbol{z})$，拆开

$$
\begin{aligned}
\text{ELBO} &= \mathbb{E}_{\boldsymbol{z}\sim q_\phi(\boldsymbol{z}\mid\boldsymbol{x})}\left[\log \frac{p_\theta(\boldsymbol{x}\mid\boldsymbol{z})p(\boldsymbol{z})}{q_\phi(\boldsymbol{z}\mid\boldsymbol{x})} \right] \\
&= \underbrace{\mathbb{E}_{\boldsymbol{z}\sim q_\phi(\boldsymbol{z}\mid\boldsymbol{x})}\left[\log p_\theta(\boldsymbol{x}\mid\boldsymbol{z}) \right]}_{\text{Reconstruction term}}
- \underbrace{D_{\mathrm{KL}}\left(q_\phi(\boldsymbol{z}\mid\boldsymbol{x}) \| p(\boldsymbol{z})\right)}_{\text{Regularization term}}
\end{aligned}
$$

重建项 (Reconstruction term) 鼓励 Decoder 找到能解释这张图的 $\boldsymbol{z}$，也鼓励解码器根据这些 $\boldsymbol{z}$ 还原图片。对应了前面全概率公式推出的那个积分。

正则项 (Regularization term) 则让 Encoder 为偏离先验付出代价。直观地说，如果 Encoder 把每张图都藏到标准正态分布几乎抽不到的地方，训练时即使能重建，生成时也很难再找到它们。

### 训练代码

Encoder $q_\phi(\boldsymbol{z}\mid\boldsymbol{x})$ 网络输出对角高斯分布的均值 $\boldsymbol{\mu}$ 和各维的对数方差 $\log \sigma^2$。我们采样一个标准正态噪声 $\boldsymbol{\epsilon}$，用 $\boldsymbol{z}=\boldsymbol{\mu}+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon}$ 得到样本。这样，梯度就能沿着 $\boldsymbol{\mu}$ 和 $\boldsymbol{\sigma}$ 传回编码器。这叫重参数化技巧。

此时 Regularization term 有现成的公式，求和遍历隐变量的各个维度。

$$
D_{\mathrm{KL}}\!\left(q_\phi(\boldsymbol{z}\mid\boldsymbol{x})\,\|\,p(\boldsymbol{z})\right)
=\frac12\sum_j\left(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\right).
$$

Decoder $p_\theta(\boldsymbol{x}\mid\boldsymbol{z})$ 网络输出球形高斯分布的均值，协方差固定为 $\mathbf{I}$. 省去常数后，负对数似然就是均方误差的一半。

对于训练数据中的每张图 `x`，抽一个 `z` 估计 Reconstruction term，再加上 Regularization term `kl`，得到 `loss` 可以用来同时更新 Encoder 和 Decoder.

```python
mu, logvar = encoder(x)   # [batch, latent_dim]
std = (0.5 * logvar).exp()
z = mu + std * torch.randn_like(std)
x_mean = decoder(z)

recon = 0.5 * (x - x_mean).square().flatten(1).sum(1)
kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1)
loss = (recon + kl).mean()

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

## DDPM

![](./variational_diffusion_model.svg)

正向过程（从左到右）：逐步加噪，但是“加”这个词有点误导，因为我们不但要提高噪声的强度，同时还要削弱原始图片的强度，只有这样最后一步 $\boldsymbol{x}_T$ 才能接近标准正态分布。

加噪的公式：

$$
q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1}) = \mathcal{N}(\boldsymbol{x}_t; \sqrt{\alpha_t}\boldsymbol{x}_{t-1}, (1 - \alpha_t)\mathbf{I})
$$

$\sqrt{\alpha_t}$ 在 `(0, 1)` 区间，这就是在削弱原始图片的强度。为了保证 $\boldsymbol{x}_{t-1}$ 和 $\boldsymbol{x}_t$ 的协方差相同 (Variance Preserving)，因此加上方差为 $(1 - \alpha_t)\mathbf{I}$ 的高斯噪声。

不过要保持协方差相同，输入的协方差也需要是 $\mathbf{I}$，实际中 DDPM 一般和 VAE 配合使用，输入会先经过 Encoder, 满足协方差为 $\mathbf{I}$ 的条件。

为了方便书写，定义 $\beta_t = 1 - \alpha_t$，于是加噪公式还可以写成：

$$
q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1}) = \mathcal{N}(\boldsymbol{x}_t; \sqrt{1 - \beta_t}\boldsymbol{x}_{t-1}, \beta_t\mathbf{I})
$$

用上 Reparametrization trick 还可以写成

$$
\boldsymbol{x}_t = \sqrt{1 - \beta_t}\boldsymbol{x}_{t-1} + \sqrt{\beta_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})
$$

三种写法都比较常见。都是完全一样的意思。

一整条去噪轨迹的概率分布：

$$
q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0) = \prod_{t=1}^{T} q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1})
$$

$\boldsymbol{x}_{1:T}$ 是概率图模型和时间序列中常用的**序列简写符号**（类似于编程里的闭区间切片），表示从时间步 $1$ 到 $T$ 的所有状态（或随机变量）的集合：

$$
\boldsymbol{x}_{1:T} \triangleq (\boldsymbol{x}_1, \boldsymbol{x}_2, \dots, \boldsymbol{x}_T)
$$

因为前向过程是马尔可夫链（当前步 $\boldsymbol{x}_t$ 只依赖上一步 $\boldsymbol{x}_{t-1}$），根据概率链式法则，一整条轨迹的联合分布可以直接分解为每一步转移概率的连乘。

又因为每次都是加的高斯噪声，高斯噪声加上高斯噪声还是高斯噪声。可以直接写出从 $\boldsymbol{x}_0$ 到任意中间时刻 $\boldsymbol{x}_t$ 的公式，略过推导，结果是：

$$
\boldsymbol{x}_t = \sqrt{\bar{\alpha}_t}\boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})
$$

其中

$$
\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s
$$

对于 $t-1$ 时刻

$$
\boldsymbol{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1}}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})
$$

已知 $\boldsymbol{x}_{t-1}$，求 $\boldsymbol{x}_t$ 的分布很简单，上面第一条公式就是。

但是我现在要已知 $\boldsymbol{x}_t$，求 $\boldsymbol{x}_{t-1}$ 的分布。因为我们最终是要从纯噪声 $\boldsymbol{x}_T$ 反向预测原始图片 $\boldsymbol{x}_0$ 嘛。

如果用贝叶斯公式


$$
q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) = \frac{q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1}) q(\boldsymbol{x}_{t-1})}{q(\boldsymbol{x}_t)}
$$

需要知道 $q(\boldsymbol{x}_{t-1})$ 和 $q(\boldsymbol{x}_t)$，但是我们不知道这种全局的分布信息。

应对方法是指定一个原图 $\boldsymbol{x}_0$，然后求条件分布 $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0)$.

$q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0)$ 也是高斯分布（比较显然，可以想象一下），定义它的均值 $\tilde{\boldsymbol{\mu}}_{t}$ 和方差 $\tilde{\beta}_t$ (注意下标)。下面直接给出结果：

$$
\begin{aligned}
q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0) &= \mathcal{N}(\boldsymbol{x}_{t-1}; \tilde{\boldsymbol{\mu}}_{t}, \tilde{\beta}_t\mathbf{I}) \\
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0) &= \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1 - \bar{\alpha}_t} \boldsymbol{x}_0 + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \boldsymbol{x}_t \\
\tilde{\beta}_t &= \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t
\end{aligned}
$$

可以这么理解：$\boldsymbol{x}_{t-1}$ 是由两个独立的高斯测量值 $\boldsymbol{x}_0$ 和 $\boldsymbol{x}_t$ 估计出来的。

1. 从 $\boldsymbol{x}_0$ 推过来：$\boldsymbol{x}_{t-1} \sim \mathcal{N}(\sqrt{\bar{\alpha}_{t-1}}\boldsymbol{x}_0, 1 - \bar{\alpha}_{t-1})$.

2. 从 $\boldsymbol{x}_t$ 倒推回去：因为 $\boldsymbol{x}_t = \sqrt{\alpha_t}\boldsymbol{x}_{t-1} + \sqrt{\beta_t}\boldsymbol{\epsilon}$，把式子除以 $\sqrt{\alpha_t}$ 反解出 $\boldsymbol{x}_{t-1}$ 的观测值 $\frac{\boldsymbol{x}_t}{\sqrt{\alpha_t}}$，它的方差是 $\sigma_2^2 = \frac{\beta_t}{\alpha_t}$.

在统计学里，用两个独立的高斯观测去估计同一个量，**总精度（方差的倒数）等于两个精度直接相加**（就像并联电阻 $\frac{1}{R} = \frac{1}{R_1} + \frac{1}{R_2}$）：

$$
\frac{1}{\tilde{\beta}_t} = \frac{1}{\sigma_1^2} + \frac{1}{\sigma_2^2} = \frac{1}{1 - \bar{\alpha}_{t-1}} + \frac{\alpha_t}{\beta_t} = \frac{\beta_t + \alpha_t - \bar{\alpha}_t}{(1 - \bar{\alpha}_{t-1})\beta_t} = \frac{1 - \bar{\alpha}_t}{(1 - \bar{\alpha}_{t-1})\beta_t}
$$

倒过来即得（注：$\alpha_t + \beta_t = 1$）

$$
\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t
$$

两个观测值合并出的最佳均值估计，就是按各自的精度（即对方方差的占比）做凸组合（系数非负且和为 1）加权平均：

$$
\tilde{\boldsymbol{\mu}}_t = \frac{\sigma_2^2}{\sigma_1^2 + \sigma_2^2} (\sqrt{\bar{\alpha}_{t-1}}\boldsymbol{x}_0) + \frac{\sigma_1^2}{\sigma_1^2 + \sigma_2^2} \left(\frac{\boldsymbol{x}_t}{\sqrt{\alpha_t}}\right)
$$

代入 

$$
\begin{aligned}
\sigma_1^2 &= 1 - \bar{\alpha}_{t-1} \\
\sigma_2^2 &= \frac{\beta_t}{\alpha_t}
\end{aligned}
$$

上下同乘 $\alpha_t$，就能直接写出上面的 $\tilde{\boldsymbol{\mu}}_t$。

因为我们求的是 $\boldsymbol{x}_t, \boldsymbol{x}_0$ 条件下的分布，我们已知这两者，也就是已知 $\boldsymbol{x}_0$ 到 $\boldsymbol{x}_t$ 加的噪声 $\boldsymbol{\epsilon}'$. 它不是一个随机变量，而是一个确定的向量。把 $\boldsymbol{x}_0$ 用 $\boldsymbol{x}_t$ 和 $\boldsymbol{\epsilon}'$ 表示出来：

$$
\boldsymbol{x}_t = \sqrt{\bar{\alpha}_t} \boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} \implies \boldsymbol{x}_0 = \frac{1}{\sqrt{\bar{\alpha}_t}}\left(\boldsymbol{x}_t - \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}'\right)
$$

代入 $\tilde{\boldsymbol{\mu}}_t$ 并化简，得到

$$
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{\epsilon}') = \frac{1}{\sqrt{\alpha_t}} \left( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}' \right)
$$

可以看到首先对 $\boldsymbol{x}_t$ 减去了 $t-1$ 到 $t$ 加入的噪声方差与总噪声方差之比的高斯噪声，然后再除以 $\sqrt{\alpha_t}$ 把前向缩小原始信号的比例还原回去（记住 $\tilde{\boldsymbol{\mu}}_t$ 是对 $\boldsymbol{x}_{t-1}$ 的均值的估计）。这个式子更好理解，且符合神经网络预测噪声的训练目标，所以实际中一般都用它。

有了这些准备工作，现在考虑训练 Loss.

前面一直用 $q$ 表示正向过程（加噪），而 $p$ 表示反向过程（去噪）。我们希望训练一个神经网络 $\theta$ 来近似真实分布 $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)$. 生成出 $\boldsymbol{x}$ 的概率用 $p(\boldsymbol{x})$ 表示。

训练模型的终极目标是**极大似然估计**：让生成器赋予真实数据 $x_0$ 的概率 $p_\theta(x_0)$ 尽可能大，等价于最大化：

$$
\mathbb{E}_{\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)}[\log p_\theta(\boldsymbol{x}_0)]
$$

需要计算 $\log p(\boldsymbol{x})$:

$$
\begin{aligned}
\log p(\boldsymbol{x}) &= \log \int p(\boldsymbol{x}_{0:T}) d\boldsymbol{x}_{1:T} \\
&= \log \int \frac{p(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0) d\boldsymbol{x}_{1:T} \\
&= \log \mathbb{E}_{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \left[ \frac{p(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \right] \\
&\geq \mathbb{E}_{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \left[ \log \frac{p(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \right]
\end{aligned}
$$

最后一行使用了琴生不等式（Jensen's Inequality）。把最后一行取负数作为 Loss.

$$
\mathbb{E}_{\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)}[\log p_\theta(\boldsymbol{x}_0)] \geq \mathbb{E}_{\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)}\left[ \mathbb{E}_{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \left[ \log \frac{p_\theta(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \right] \right] = -L
$$

两层期望合并，成为对整个轨迹 $\boldsymbol{x}_{0:T} \sim q(\boldsymbol{x}_{0:T})$ 的期望，简记为 $\mathbb{E}_q$，就得到：

$$
\begin{aligned}
L
&= \mathbb{E}_q \left[
    -\log \frac{p_\theta(\boldsymbol{x}_{0:T})}
    {q(\boldsymbol{x}_{1:T}\mid\boldsymbol{x}_0)}
\right] \\

&= \mathbb{E}_q \left[
    -\log p(\boldsymbol{x}_T)
    -\sum_{t=1}^{T}
    \log \frac{
        p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)
    }{
        q(\boldsymbol{x}_t\mid\boldsymbol{x}_{t-1})
    }
\right] \\

&= \mathbb{E}_q \left[
    -\log \frac{p(\boldsymbol{x}_T)}
    {q(\boldsymbol{x}_T\mid\boldsymbol{x}_0)}
    -\sum_{t=2}^{T}
    \log \frac{
        p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)
    }{
        q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)
    }
    -\log p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_1)
\right] \\

&= \mathbb{E}_q \left[
    D_{\mathrm{KL}}\left(
        q(\boldsymbol{x}_T\mid\boldsymbol{x}_0)
        \,\|\, p(\boldsymbol{x}_T)
    \right)
    +\sum_{t=2}^{T}
    D_{\mathrm{KL}}\left(
        q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)
        \,\|\, p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)
    \right)
    -\log p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_1)
\right]
\end{aligned}
$$

有三个部分：

1. Prior matching term: $D_{\mathrm{KL}}\left( q(\boldsymbol{x}_T\mid\boldsymbol{x}_0) \,\|\, p(\boldsymbol{x}_T) \right)$ 只要时间步足够多，$q(\boldsymbol{x}_T\mid\boldsymbol{x}_0)$ 就会接近标准正态分布 $p(\boldsymbol{x}_T)$，这个 KL 散度就会很小。没有可以学习的东西。
2. Reconstruction term: $-\log p_\theta(\boldsymbol{x}_0\mid\boldsymbol{x}_1)$ 对应最后一步的去噪，实际工程实现中通常不会特殊处理。
3. Denoising matching term: 这是重点，下面详细说明：

首先把每个时间步对应的项拆出来：

$$
L_{t-1} = D_{\mathrm{KL}}\left( q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0) \,\|\, p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t) \right)
$$

我们已经知道 $q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)$ 是高斯分布，均值 $\tilde{\boldsymbol{\mu}}_t$ 和方差 $\tilde{\beta}_t$ 也都有了。因此 $p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)$ 也可以设为高斯分布，方差不需要学习，可以直接设为 $q$ 的方差，即 $\tilde{\beta}_t\mathbf{I}$. 重点就在于学习均值 $\boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t)$.

$$
\begin{aligned}
q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0) &= \mathcal{N}(\boldsymbol{x}_{t-1}; \tilde{\boldsymbol{\mu}}_{t}(\boldsymbol{x}_t, \boldsymbol{x}_0), \tilde{\beta}_t\mathbf{I}) \\
p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t) &= \mathcal{N}(\boldsymbol{x}_{t-1}; \boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t), \tilde{\beta}_t\mathbf{I})
\end{aligned}
$$

这两个协方差矩阵完全相同（都是 $\tilde{\beta}_t\mathbf{I}$）的高斯分布，其 KL 散度公式非常简洁，为均值之间的加权 L2 距离：

$$
L_{t-1} =  \frac{1}{2\sigma_t^2} \left\| \tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0) - \boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t) \right\|^2
$$

（注：如果把反向过程的方差设为其他固定常数 $\sigma_t^2\mathbf{I}$，比如原论文里也尝试过的 $\beta_t\mathbf{I}$，KL 散度后面会多出一个只与方差和维度有关的常数项 $C$。由于 $C$ 不含可学习参数 $\theta$，优化时直接忽略即可。）

接下来把我们想要把前面推出来的 $\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{\epsilon}')$ 代入。也就是这个

$$
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{\epsilon}') = \frac{1}{\sqrt{\alpha_t}} \left( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}' \right)
$$

在外层的期望 $\mathbb{E}_q$ 下，通过重参数化可以把对 $(\boldsymbol{x}_0, \boldsymbol{x}_t)$ 的采样改写为对原图 $\boldsymbol{x}_0$ 和标准高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})$ 的采样，此时 $\boldsymbol{x}_t = \sqrt{\bar{\alpha}_t}\boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}$，前面的确定向量 $\boldsymbol{\epsilon}'$ 对应的就是这里采样出来的 $\boldsymbol{\epsilon}$：

$$
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{\epsilon}) = \frac{1}{\sqrt{\alpha_t}} \left( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon} \right)
$$

观察这个式子：无论是训练还是推理，带噪图片 $\boldsymbol{x}_t$ 本身就是神经网络的输入（已知量），唯一未知的就是混在里面的噪声 $\boldsymbol{\epsilon}$.

既然如此，与其让神经网络从头拟合整个均值 $\boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t)$，不如直接把 $\boldsymbol{\mu}_\theta$ 参数化成和 $\tilde{\boldsymbol{\mu}}_t$ 完全一致的形式，只让网络去预测其中的噪声 $\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t)$：

$$
\boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t) \right)
$$

把上面两式同时代入 $\mathbb{E}_q[L_{t-1}]$，两边的 $\boldsymbol{x}_t$ 恰好相减消掉，只剩下真实噪声与预测噪声的误差：

$$
\begin{aligned} \mathbb{E}_q[L_{t-1}] &= \mathbb{E}_{\boldsymbol{x}_0, \boldsymbol{\epsilon}} \left[ \frac{1}{2\tilde{\beta}_t} \left\Vert{} \frac{1}{\sqrt{\alpha_t}} \left( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon} \right) - \frac{1}{\sqrt{\alpha_t}} \left( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t) \right) \right\Vert{}^2 \right] \\ &= \mathbb{E}_{\boldsymbol{x}_0, \boldsymbol{\epsilon}} \left[ \frac{\beta_t^2}{2\tilde{\beta}_t \alpha_t (1 - \bar{\alpha}_t)} \left\Vert{} \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\left(\sqrt{\bar{\alpha}_t}\boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, t\right) \right\Vert{}^2 \right] \end{aligned}
$$

到这里已经非常接近最终的训练目标了，只剩下前面那一项随时间步 $t$ 变化的权重系数 $\frac{\beta_t^2}{2\tilde{\beta}_t \alpha_t (1 - \bar{\alpha}_t)}$.

DDPM 论文通过实验发现：直接把这个系数丢掉，不仅实现更简单，生成图像的质量反而比保留原始权重时更好。

直观原因在于不同时间步的难度分配：当 $t$ 很小时（图片只加了一点点噪声），原公式里的系数非常大，导致模型把大量容量花在相对容易的微小细节去噪上；去掉系数后，相当于压低了小 $t$ 时的权重，让网络更加专注于大 $t$ 时困难的、决定图像整体结构的去噪任务。此外，实际训练时不需要每次都把 $t = 2 \dots T$ 全部求和算一遍，而是随机均匀采样一个时间步 $t \sim \text{Uniform}(\{1, \dots, T\})$. 这样也顺便把 $t=1$ 对应的 Reconstruction term 统一了进来。于是得到 DDPM 最终的简化损失函数：

$$
L_{\text{simple}}(\theta) = \mathbb{E}_{t, \boldsymbol{x}_0, \boldsymbol{\epsilon}} \left[ \left\Vert{} \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\left(\sqrt{\bar{\alpha}_t}\boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, t\right) \right\Vert{}^2 \right]
$$

经过一大串变分下界与贝叶斯推导，最终落地的训练目标出奇地简洁：随机选一步 $t$ 加噪，让神经网络预测刚才加进去的高斯噪声，计算 MSE 即可。

### 实现

先放伪代码：

**训练过程（Training）**

1. 从数据集中采样一张原图 $\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)$。
2. 随机均匀采样一个时间步 $t \sim \text{Uniform}(\{1, \dots, T\})$。
3. 采样标准高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})$。
4. 利用闭式公式一步加噪得到 $\boldsymbol{x}_t = \sqrt{\bar{\alpha}_t}\boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}$。
5. 将 $(\boldsymbol{x}_t, t)$ 输入网络得到预测噪声 $\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t)$，对 $\Vert{}\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t)\Vert{}^2$ 求梯度并更新参数 $\theta$。
6. 重复上述步骤直至收敛。

**采样 / 生成过程（Sampling）**

1. 从标准正态分布采样纯噪声 $\boldsymbol{x}_T \sim \mathcal{N}(0, \mathbf{I})$。
2. 从 $t = T$ 倒序循环到 $1$：
* 若 $t > 1$，采样随机噪声 $\boldsymbol{z} \sim \mathcal{N}(0, \mathbf{I})$；若 $t = 1$，令 $\boldsymbol{z} = \mathbf{0}$（最后一步直接输出均值，不再注入随机噪声污染最终图像）。
* 利用网络预测的噪声算出反向分布 $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0)$ 的均值，并用重参数化采样出上一步状态：

$$
\boldsymbol{x}_{t-1} = \boldsymbol{\mu}_\theta + \sigma_t \boldsymbol{z} = \frac{1}{\sqrt{\alpha_t}} \left( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t) \right) + \sigma_t \boldsymbol{z}
$$

（其中标准差 $\sigma_t$ 按推导应为 $\sqrt{\tilde{\beta}_t}$. 论文也尝试了取 $\sqrt{\beta_t}$，实验表明两者在效果上非常接近。）

3. 循环结束后输出 $\boldsymbol{x}_0$，即生成的图片。

### 结果分析

我们理解一下上面这个 $\boldsymbol{x}_{t-1}$ 的采样公式。

网络预测出噪声 $\boldsymbol{\epsilon}_\theta$ 后，按前向公式反推，这一步“一步到位”估出来的原图 $\hat{\boldsymbol{x}}_0$ 就是：

$$
\hat{\boldsymbol{x}}_0 = \frac{1}{\sqrt{\bar{\alpha}_t}}\left(\boldsymbol{x}_t - \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}_\theta\right) \iff \boldsymbol{x}_t = \sqrt{\bar{\alpha}_t}\hat{\boldsymbol{x}}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}_\theta
$$

现在把右边这个 $\boldsymbol{x}_t$ 直接代回 $\boldsymbol{x}_{t-1}$ 采样公式的均值项里（利用 $\frac{\sqrt{\bar{\alpha}_t}}{\sqrt{\alpha_t}} = \sqrt{\bar{\alpha}_{t-1}}$ 和 $1 - \beta_t = \alpha_t$）：

$$
\begin{aligned}
\boldsymbol{\mu}_\theta &= \frac{1}{\sqrt{\alpha_t}} \left( \sqrt{\bar{\alpha}_t}\hat{\boldsymbol{x}}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}_\theta - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta \right) \\
  &= \sqrt{\bar{\alpha}_{t-1}}\hat{\boldsymbol{x}}_0 + \frac{1}{\sqrt{\alpha_t}} \cdot \frac{1 - \bar{\alpha}_t - \beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta \\
  &= \sqrt{\bar{\alpha}_{t-1}}\hat{\boldsymbol{x}}_0 + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta
\end{aligned}
$$

再算一下 $\boldsymbol{\epsilon}_\theta$ 系数平方，你会发现一个极其工整的恒等式：

$$
\left(\frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{\sqrt{1 - \bar{\alpha}_t}}\right)^2 + \underbrace{\frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t}_{\tilde{\beta}_t} = 1 - \bar{\alpha}_{t-1}
$$

也就是说，当 $\sigma_t = \sqrt{\tilde{\beta}_t}$ 时，DDPM 的采样公式可以**等价改写**成：

$$
\boldsymbol{x}_{t-1} = \underbrace{\sqrt{\bar{\alpha}_{t-1}}\,\hat{\boldsymbol{x}}_0}_{\text{削弱后的预测原图}} + \underbrace{\sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2}\,\boldsymbol{\epsilon}_\theta}_{\text{保留的旧噪声方向}} + \underbrace{\sigma_t\,\boldsymbol{z}}_{\text{新加入的随机噪声}}
$$

对照一下 $t-1$ 时刻的标准前向分布：

$$\boldsymbol{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\,\boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1}}\,\boldsymbol{\epsilon}$$

可以看出，采样公式为了凑出 $t-1$ 时刻需要的总噪声方差 $1 - \bar{\alpha}_{t-1}$，把方差分成了两份：

1. 旧噪声 $\boldsymbol{\epsilon}_\theta$（方差占 $1 - \bar{\alpha}_{t-1} - \sigma_t^2$）
2. 新噪声 $\boldsymbol{z}$（方差占 $\sigma_t^2$）

接下来我们要做一个有点疯狂的事情：令 $\sigma_t = 0$，也就是不再注入新的随机噪声 $\boldsymbol{z}$，只保留旧噪声 $\boldsymbol{\epsilon}_\theta$。那么采样公式就变成：

$$
\boldsymbol{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\,\hat{\boldsymbol{x}}_0 + \sqrt{1 - \bar{\alpha}_{t-1}}\,\boldsymbol{\epsilon}_\theta
$$

这样做模型能适应吗？是免训练的吗？答案是肯定的。

本质原因是这样做并没有改变：

$$
q(\boldsymbol{x}_{t-1}\vert{}\boldsymbol{x}_0) = \mathcal{N}(\sqrt{\bar{\alpha}_{t-1}}\boldsymbol{x}_0, (1 - \bar{\alpha}_{t-1})\mathbf{I})
$$

这一边缘分布。只要每一步时间步我们都能得到符合这一边缘分布的采样，那么最终得到的图片 $\boldsymbol{x}_0$ 也会符合原始数据分布 $q(\boldsymbol{x}_0)$，不会出现偏差。

这样改动真正的影响在于，只有当 $\sigma_t = \sqrt{\tilde{\beta}_t}$ 时，$q(\boldsymbol{x}_{t-1}\vert{}\boldsymbol{x}_t, \boldsymbol{x}_0)$ 所对应的加噪过程才是马尔可夫的。如果考虑 $\sigma_t$ 取其他值，那么加噪过程（广义的非马尔可夫前向过程）实际上是：

$$
q_\sigma(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}, \boldsymbol{x}_0) = \mathcal{N}\left( \boldsymbol{x}_t;\; c\,\boldsymbol{x}_{t-1} + \left(\sqrt{\bar{\alpha}_t} - c\sqrt{\bar{\alpha}_{t-1}}\right)\boldsymbol{x}_0,\; \frac{1 - \bar{\alpha}_t}{1 - \bar{\alpha}_{t-1}}\sigma_t^2\,\mathbf{I} \right)
$$

其中系数 $c$ 为

$$
c = \frac{\sqrt{(1 - \bar{\alpha}_t)(1 - \bar{\alpha}_{t-1} - \sigma_t^2)}}{1 - \bar{\alpha}_{t-1}}
$$

可见 $\sqrt{\bar{\alpha}_t} - c\sqrt{\bar{\alpha}_{t-1}} = 0$ 时才能消掉 $\boldsymbol{x}_0$，解出来就是 $\sigma_t^2 = \tilde{\beta}_t$.

但是由于我们只是在推理过程修改 $\sigma_t$，所以没有任何副作用！实际上它可以取区间 $[0, \sqrt{1 - \bar{\alpha}_{t-1}}]$ 内的任何值。

## DDIM

DDIM 与 DDPM 的唯一区别就是

$$
\sigma_t = 0
$$

没了。

表面上是一个非常简单的改动，实际上带来的效果非常显著。

- 推理加速
- 完全确定的推理过程
- DDIM Inversion：有了确定的去噪过程，就可以倒着算

## Score Matching

到目前为止，我们从极大似然和变分下界（ELBO）出发，一路靠概率和代数推导出了 DDPM 和 DDIM。

但是，整个过程仍然让人迷惑。尤其是单看最后的推理过程的时候，为什么神经网络去噪的每一步都直接算出来了一个原始的干净时间步分布的 $\hat{\boldsymbol{x}}_0$，以及噪声？然后再把噪声缩放加权相加，得到满足上一时间步分布的 $\boldsymbol{x}_{t-1}$. 看起来好像在绕一个大圈子。

要回答这个问题，我们需要暂时忘掉 VAE 和 ELBO，去看看同一时期学术界的另一条平行路线 Score Matching（分数匹配）。

### 能量模型

开始之前，先回忆一下分类任务里的 Softmax.

假设你在做 10 分类（猫、狗、飞机……），神经网络输出 10 个任意实数（logits）：$f_1, f_2, \dots, f_{10}$.

这些数有正有负，加起来也不等于 1，不能直接当概率。为了转换成合法的概率分布，我们用的是 Softmax.

1. 套个指数 $e^{(\cdot)}$：把所有数变成正数；
2. 归一化：让所有类别的概率加起来刚好等于 1。

$$
p(y=i) = \frac{e^{f_i}}{\sum_{j=1}^{10} e^{f_j}}
$$

到了生成模型，我们不做分类了，而是想让神经网络直接给任意一张图片 $\boldsymbol{x}$ 打个分，输出“这张图是真实照片的概率” $p_\theta(\boldsymbol{x})$.

1. 让神经网络给输入图片 $\boldsymbol{x}$ 打一个任意实数分 $f_\theta(\boldsymbol{x})$（越像真图，分数越高）。
2. 然后取 Softmax，因为像素是连续值，求和 $\sum$ 就变成了积分 $\int$.

$$
p_\theta(\boldsymbol{x}) = \frac{e^{f_\theta(\boldsymbol{x})}}{\int e^{f_\theta(\boldsymbol{x})}\, d\boldsymbol{x}}
$$

借用统计物理的习惯，我们把打分反过来叫能量 $E_\theta(\boldsymbol{x}) = -f_\theta(\boldsymbol{x})$。逻辑是“能量越低越稳定、出现概率越大”（就像小球总是滚到山谷最低点），所以真实图片能量低、乱码噪声能量高。

另外分母叫做配分函数 (Partition Function)

$$
Z_\theta = \int e^{-E_\theta(\boldsymbol{x})}\, d\boldsymbol{x}
$$

合起来就是

$$
p_\theta(\boldsymbol{x}) = \frac{1}{Z_\theta} e^{-E_\theta(\boldsymbol{x})}
$$

但是我们又遇到了类似的问题：$Z_\theta$ 在高维图像空间里根本积不出来。这时 Score Function 出场了

$$
\begin{aligned}
\boldsymbol{s}_\theta(\boldsymbol{x}) &= \nabla_{\boldsymbol{x}} \log p_\theta(\boldsymbol{x}) \\
  &= -\nabla_{\boldsymbol{x}} E_\theta(\boldsymbol{x}) - \nabla_{\boldsymbol{x}} \log Z_\theta \\
  &= -\nabla_{\boldsymbol{x}} E_\theta(\boldsymbol{x})
\end{aligned}
$$

由于 $\log Z_\theta$ 是一个常数（不依赖于 $\boldsymbol{x}$），所以它的梯度为零。

假设我们学习好了 $\theta$，采样过程就是随机取一个初始点 $\boldsymbol{x}_T \sim \mathcal{N}(0, \mathbf{I})$，然后沿着梯度 $\nabla_{\boldsymbol{x}} \log p_\theta(\boldsymbol{x})$ 的方向迭代更新。

为了防止所有点全扎堆卡在同一个山头（局部极值，导致生成失去多样性），每走一步顺便加一点点高斯抖动（朗之万动力学）。

$$
\boldsymbol{x}_{k+1} = \boldsymbol{x}_k + \frac{\eta}{2} \boldsymbol{s}_\theta(\boldsymbol{x}_k) + \sqrt{\eta}\,\boldsymbol{z}_k, \quad \boldsymbol{z}_k \sim \mathcal{N}(0, \mathbf{I})
$$

我们已经解决了问题的一半：采样，或者说模型推理。现在来看如何训练。

### Denoising Score Matching

#### 一张图的情况

先考虑最最简单的情况：整个训练集或者说整个世界只有一张合法的图片，记作图像空间里的一个点 $\boldsymbol{a}$。

这时 $p_{\text{data}}(\boldsymbol{x}) = \delta(\boldsymbol{x}-\boldsymbol{a})$ 是一个只在 $\boldsymbol{a}$ 点无穷高、其余地方全为 $0$ 的狄拉克 $\delta$ 函数。

在 $\boldsymbol{a}$ 点之外的任何位置，概率都是 $0$，$\log 0$ 没定义，梯度压根不存在。

为了解决这个问题，我们给 $\boldsymbol{a}$ 加高斯噪声。得到平滑的分布：

$$
q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{a}) = \mathcal{N}(\tilde{\boldsymbol{x}};\, \boldsymbol{a},\, \sigma^2\mathbf{I})
$$

此时整个空间处处都有非零概率了！就好像是把一个尖峰拍扁成了小山。直接把它的对数写出来求导，算它的 Score：

$$
\begin{aligned}
&\log q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{a}) = -\frac{\Vert{}\tilde{\boldsymbol{x}} - \boldsymbol{a}\Vert{}^2}{2\sigma^2} + C \\
&\implies \nabla_{\tilde{\boldsymbol{x}}} \log q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{a}) = \frac{\boldsymbol{a} - \tilde{\boldsymbol{x}}}{\sigma^2}
\end{aligned}
$$

第二行就是 Score. 几何意义很直观：向量 $\boldsymbol{a} - \tilde{\boldsymbol{x}}$ 就是一根从当前带噪点 $\tilde{\boldsymbol{x}}$ 指向原图 $\boldsymbol{a}$ 的箭头。离原图越远，拉力越大；到达原图时箭头归零。

训练方法：随便抽个噪声 $\boldsymbol{\epsilon}$ 算出 $\tilde{\boldsymbol{x}}$，拿 MSE 让神经网络 $\boldsymbol{s}_\theta(\tilde{\boldsymbol{x}})$ 去拟合 $\frac{\boldsymbol{a} - \tilde{\boldsymbol{x}}}{\sigma^2}$ 就行。

对照采样（推理）步骤来看，这样做确实可以采样得到 $\boldsymbol{a}$ 附近的点。

#### 两张图的情况

现在数据集里有两张图：$\boldsymbol{a}$ 和 $\boldsymbol{b}$，各占 50% 概率。给它们各自加上标准差为 $\sigma$ 的高斯噪声后，整体分布变成了两座山峰叠在一起的高斯混合模型：

$$
q_\sigma(\tilde{\boldsymbol{x}}) = \frac{1}{2} q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{a}) + \frac{1}{2} q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{b})
$$

用对数求导法则 $\nabla \log f = \frac{\nabla f}{f}$ 以及反过来的 $\nabla q = q \nabla \log q$，只需两步：

$$
\begin{aligned} \nabla_{\tilde{\boldsymbol{x}}} \log q_\sigma(\tilde{\boldsymbol{x}}) &= \frac{\frac{1}{2}\nabla_{\tilde{\boldsymbol{x}}} q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{a}) + \frac{1}{2}\nabla_{\tilde{\boldsymbol{x}}} q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{b})}{q_\sigma(\tilde{\boldsymbol{x}})} \\ &= \underbrace{\frac{\frac{1}{2}q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{a})}{q_\sigma(\tilde{\boldsymbol{x}})}}_{w_a \,=\, q(\boldsymbol{a}\mid\tilde{\boldsymbol{x}})} \nabla_{\tilde{\boldsymbol{x}}} \log q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{a}) + \underbrace{\frac{\frac{1}{2}q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{b})}{q_\sigma(\tilde{\boldsymbol{x}})}}_{w_b \,=\, q(\boldsymbol{b}\mid\tilde{\boldsymbol{x}})} \nabla_{\tilde{\boldsymbol{x}}} \log q_\sigma(\tilde{\boldsymbol{x}} \mid \boldsymbol{b}) \end{aligned}
$$

仔细看系数 $w_a$ 和 $w_b$：由贝叶斯公式，它们恰好就是“看到带噪图 $\tilde{\boldsymbol{x}}$ 后，它来自 $\boldsymbol{a}$ 还是 $\boldsymbol{b}$ 的后验概率”，且 $w_a + w_b = 1$！把第一步算好的单点箭头代进去：

$$
\nabla_{\tilde{\boldsymbol{x}}} \log q_\sigma(\tilde{\boldsymbol{x}}) = w_a \frac{\boldsymbol{a} - \tilde{\boldsymbol{x}}}{\sigma^2} + w_b \frac{\boldsymbol{b} - \tilde{\boldsymbol{x}}}{\sigma^2} = \frac{(w_a \boldsymbol{a} + w_b \boldsymbol{b}) - \tilde{\boldsymbol{x}}}{\sigma^2}
$$

直觉上非常合理：

- 如果 $\tilde{\boldsymbol{x}}$ 离 $\boldsymbol{a}$ 很近，$w_a \approx 1, w_b \approx 0$，箭头死死指向 $\boldsymbol{a}$；
- 如果 $\tilde{\boldsymbol{x}}$ 落在 $\boldsymbol{a}$ 和 $\boldsymbol{b}$ 正中间，$w_a = w_b = 0.5$，箭头指向两者的中点（左右拉力刚好抵消，此时靠朗之万动力学里那一点随机噪声 $\sqrt{\eta}\boldsymbol{z}$ 轻轻推一把，就能打破对称，滑向 $\boldsymbol{a}$ 或 $\boldsymbol{b}$ 中的某一边）。

现在假设我们偷懒，继续沿用第一步“只有 1 张图”的傻瓜训练法：每次训练随机挑 $\boldsymbol{a}$ 或 $\boldsymbol{b}$ 中的一张，加噪得到 $\tilde{\boldsymbol{x}}$，强行让网络 $\boldsymbol{s}_\theta(\tilde{\boldsymbol{x}})$ 用 MSE 去拟合指向那一张图的箭头（抽到 $\boldsymbol{a}$ 就拟合 $\boldsymbol{v}_a = \frac{\boldsymbol{a}-\tilde{\boldsymbol{x}}}{\sigma^2}$，抽到 $\boldsymbol{b}$ 就拟合 $\boldsymbol{v}_b = \frac{\boldsymbol{b}-\tilde{\boldsymbol{x}}}{\sigma^2}$）。

站在神经网络的视角想一想：当它看到某一张模糊的 $\tilde{\boldsymbol{x}}$ 时，它并不知道这张图是猫加噪来的还是狗加噪来的——它只知道在这位置上，训练标签有 $w_a$ 的概率要求它输出 $\boldsymbol{v}_a$，有 $w_b$ 的概率要求它输出 $\boldsymbol{v}_b$。为了让均方误差 

$$
w_a\Vert{}\boldsymbol{s} - \boldsymbol{v}_a\Vert{}^2 + w_b\Vert{}\boldsymbol{s} - \boldsymbol{v}_b\Vert{}^2
$$

最小，对 $\boldsymbol{s}$ 求导令其为 $0$，网络学到的最优解必然是按概率加权的平均值：

$$
\boldsymbol{s}^*(\tilde{\boldsymbol{x}}) = w_a \boldsymbol{v}_a + w_b \boldsymbol{v}_b = \nabla_{\tilde{\boldsymbol{x}}} \log q_\sigma(\tilde{\boldsymbol{x}})
$$

这不偏不倚，刚好就是上面算出来的真实双峰 Score！ 这就是 Denoising Score Matching（去噪分数匹配）的全部精髓：用单张图的条件箭头做 MSE 训练，MSE 天生求期望的特性会自动帮我们完成贝叶斯加权，直接逼近未知的全局混合分布的真实梯度。

#### 真实数据的情况

推广到包含海量图片的真实数据分布 $p_{\text{data}}(\boldsymbol{x}_0)$，只是把两项求和换成积分，公式结构一字不差：

$$
\nabla_{\tilde{\boldsymbol{x}}} \log q_\sigma(\tilde{\boldsymbol{x}}) = \mathbb{E}_{\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0 \mid \tilde{\boldsymbol{x}})} \left[ \frac{\boldsymbol{x}_0 - \tilde{\boldsymbol{x}}}{\sigma^2} \right] = \frac{\mathbb{E}[\boldsymbol{x}_0 \mid \tilde{\boldsymbol{x}}] - \tilde{\boldsymbol{x}}}{\sigma^2}
$$

（这个等式在统计学里叫 Tweedie 公式。）

Noise Conditional Score Networks (NCSN)：我们可以把 $\sigma$ 设为一个随时间步 $t$ 变化的函数 $\sigma_t$，得到一连串不同时间步下的带噪分布 $q_{\sigma_t}(\tilde{\boldsymbol{x}}_t)$，以及对应的 Score $\nabla_{\tilde{\boldsymbol{x}}_t} \log q_{\sigma_t}(\tilde{\boldsymbol{x}}_t)$。满足

$$
\sigma_1 < \sigma_2 < \dots < \sigma_T
$$

模型的加噪过程即为

$$
q_t(\boldsymbol{x}_t \mid \boldsymbol{x}_0) = \mathcal{N}(\boldsymbol{x}_0,\, \sigma_t^2\mathbf{I})
$$

这样做使得采样时可以先从大的 $\sigma_T$ 开始，此时大噪声会让概率分布更均匀地铺满整个空间，方便模型学习梯度。

如果把 DDPM 前向边缘分布

$$
q(\boldsymbol{x}_t \mid \boldsymbol{x}_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t}\boldsymbol{x}_0, (1 - \bar{\alpha}_t)\mathbf{I})
$$

代入单个点的 Score 公式

$$
\nabla_{\boldsymbol{x}_t} \log q(\boldsymbol{x}_t \mid \boldsymbol{x}_0) = -\frac{\boldsymbol{x}_t - \sqrt{\bar{\alpha}_t}\boldsymbol{x}_0}{1 - \bar{\alpha}_t} = -\frac{\boldsymbol{\epsilon}}{\sqrt{1 - \bar{\alpha}_t}}
$$

于是

$$
\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t) = -\sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{s}_\theta(\boldsymbol{x}_t, t)
$$

两条线在此刻合流：DDPM 预测噪声和 Score Matching 预测概率梯度场本质上是一回事。

区别在于，DDPM 是 VP (Variance Preserving) 的马尔可夫前向过程，噪声方差随时间步变化；而 Score Matching 是 VE (Variance Exploding) 的非马尔可夫前向过程，噪声方差随时间步单调增加。

## SDE

为了得到一个大一统的理论，需要使用随机微分方程（Stochastic Differential Equation, SDE）来描述整个加噪和去噪的连续过程。因为 $\Delta t \to 0$ 时能简化很多东西。

**VP-SDE**

SDE 视角下的 DDPM 就是 VP-SDE（Variance Preserving SDE）：

DDPM 单步加噪（设单步加噪量 $\beta_i$ 正比于步长 $\Delta t$ 也即 $\beta_i = \beta(t_i)\,\Delta t$）

$$
\boldsymbol{x}_{t+\Delta t} = \sqrt{1 - \beta(t)\Delta t}\,\boldsymbol{x}_t + \sqrt{\beta(t)\Delta t}\,\boldsymbol{\epsilon}
$$

当 $\Delta t \to 0$ 时，$\sqrt{1 - \beta\Delta t} \to 1 - \frac{1}{2}\beta\Delta t$，有

$$
\begin{aligned}
d\boldsymbol{x} &= \lim_{\Delta t \to 0} (\boldsymbol{x}_{t+\Delta t} - \boldsymbol{x}_t) \\
  &= \lim_{\Delta t \to 0} \left( -\frac{1}{2}\beta(t)\Delta t\,\boldsymbol{x}_t + \sqrt{\beta(t)\Delta t}\,\boldsymbol{\epsilon} \right) \\
  &= -\frac{1}{2}\beta(t)\boldsymbol{x}\,dt + \sqrt{\beta(t)}\,d\boldsymbol{w}
\end{aligned}
$$

$\boldsymbol{w}$ 是一个标准布朗运动（Wiener Process），它的增量 $d\boldsymbol{w}$ 服从 $\mathcal{N}(0, dt)$.

得到 VP-SDE：

$$
d\boldsymbol{x} = -\frac{1}{2}\beta(t)\boldsymbol{x}\,dt + \sqrt{\beta(t)}\,d\boldsymbol{w}
$$

可以看到如果没有第二项（Diffusion 项）的话，第一项（Drift 项）会让 $\boldsymbol{x}$ 随时间指数衰减到 $\boldsymbol{0}$，也就是原点。加上 Diffusion 项后，$\boldsymbol{x}$ 最终分布为标准高斯。

**VE-SDE**

VE-SDE（Variance Exploding SDE）对应 Score Matching 的 NCSN.

不缩原图，只增加噪声方差 $\sigma^2(t)$，单步增量方差为

$$
\Delta(\sigma^2) = \frac{d[\sigma^2(t)]}{dt}\Delta t
$$

得到 VE-SDE：

$$
d\boldsymbol{x} = \sqrt{\frac{d[\sigma^2(t)]}{dt}}\,d\boldsymbol{w}
$$

现在，所有扩散模型的前向过程全部统一成一个极简形式：

$$
d\boldsymbol{x} = \underbrace{\boldsymbol{f}(\boldsymbol{x}, t)\,dt}_{\text{Drift}} + \underbrace{g(t)\,d\boldsymbol{w}}_{\text{Diffusion}}
$$

速度场有很多有用的性质，其中有两条在这里特别重要。

概率总和永远等于 $1$（水流既不凭空产生也不凭空消失）。某一点密度的增加速度，等于流入减去流出，即连续性方程（Continuity Equation）：

$$
\frac{\partial p_t}{\partial t} = -\nabla \cdot (p_t \boldsymbol{v})
$$

(注：散度 $\nabla \cdot (p_t\boldsymbol{v})$ 衡量某点的净流出量，净流出为正，局部密度就下降，所以前面带负号。)