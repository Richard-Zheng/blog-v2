# 生成模型笔记

备忘。

学之前要先复习一下概率论，至少要知道什么是随机变量、概率分布、条件概率、联合概率、边缘概率、期望、方差等基本概念。

假设我们要训练一个能够生成 $256\times256$ RGB 图像的模型。

那么一张图片就可以表示为一个向量

$$
\boldsymbol{x} \in \mathbb{R}^{256\times256\times3} = \mathbb{R}^{196608}
$$

所有可能的图片一共有 $256^{196608}$ 张，包括猫、狗、风景以及各种毫无意义的随机噪声。

我们希望学习一个概率分布 $p_\theta(\boldsymbol{x})$，它给每一张可能的图片都分配一个概率。这个概率分布应该尽可能接近真实的图片分布。也就是说对于一张正常的图片它给出的概率应该较高，对于一张随机噪声图片它给出的概率应该较低。

为了区别于我们学习到的概率分布，真实的图片分布记为 $p_{\text{data}}(\boldsymbol{x})$.

注意**学习概率分布**是一个非常宽泛的说法，可以是学习到一个显式的概率密度函数，也可以是学习任何足以刻画这个概率分布的数学对象。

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


训练模型的思路是**极大似然估计**：让生成器赋予真实数据 $\boldsymbol{x}_0$ 的概率 $p_\theta(\boldsymbol{x}_0)$ 尽可能大。定义 $\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)$ 为从训练数据中随机采样，训练目标就是最大化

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

<!-- truncate -->

## VAE

从 VAE 开始引入。

VAE 引入了一个 latent variable $\boldsymbol{z}$，它的分布是标准正态分布 $p(\boldsymbol{z}) = \mathcal{N}(\boldsymbol{z}; 0, \mathbf{I})$，然后学习一个条件概率分布 $p_\theta(\boldsymbol{x}\mid\boldsymbol{z})$ 称为 Decoder，它可以把 latent variable $\boldsymbol{z}$ 映射到数据空间 $\boldsymbol{x}$。

先假设我们已经学习到了这个 Decoder. 现在随机采样很多 $\boldsymbol{z}$ 输入 Decoder 得到很多 $\boldsymbol{x}$，只要采样足够多，同一个 $\boldsymbol{x}$ 可能对应多个不同的 $\boldsymbol{z}$，因此我们可以得到**后验分布** $p_\theta(\boldsymbol{z}\mid\boldsymbol{x})$，它表示给定一张图片 $\boldsymbol{x}$，它可能对应的 latent variable $\boldsymbol{z}$ 的分布。“后验”代表了一种间接性，他是蕴含在 $p_\theta$ 中的一个分布。

我们再单独训练一个 Encoder $q_\phi(\boldsymbol{z}\mid\boldsymbol{x})$ 来近似后验分布 $p_\theta(\boldsymbol{z}\mid\boldsymbol{x})$

## DDPM

![](./variational_diffusion_model.svg)

正向过程（从左到右）：逐步加噪，但是“加”这个词有点误导，因为我们不但要提高噪声的强度，同时还要削弱原始图片的强度，只有这样最后一步 $\boldsymbol{x}_T$ 才能接近标准正态分布。

加噪的公式：

$$
q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1}) = \mathcal{N}(\boldsymbol{x}_t; \sqrt{\alpha_t}\boldsymbol{x}_{t-1}, (1 - \alpha_t)\mathbf{I})
$$

$\sqrt{\alpha_t}$ 在 `(0, 1)` 区间，这就是在削弱原始图片的强度。为了保证 $\boldsymbol{x}_{t-1}$ 和 $\boldsymbol{x}_t$ 的方差相同 (Variance Preserving)，因此加上方差为 $(1 - \alpha_t)\mathbf{I}$ 的高斯噪声。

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
\boldsymbol{x}_t = \sqrt{\overline{\alpha}_t}\boldsymbol{x}_0 + \sqrt{1 - \overline{\alpha}_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})
$$

其中

$$
\overline{\alpha}_t = \prod_{s=1}^{t} \alpha_s
$$

对于 $t-1$ 时刻

$$
\boldsymbol{x}_{t-1} = \sqrt{\overline{\alpha}_{t-1}}\boldsymbol{x}_0 + \sqrt{1 - \overline{\alpha}_{t-1}}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})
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

可以看到首先对 $\boldsymbol{x}_t$ 减去了 $t-1$ 到 $t$ 加入的噪声方差与总噪声方差之比的高斯噪声，然后再除以 $\sqrt{\alpha_t}$ 把前向缩小原始信号的比例还原回去。这个式子更好理解，且符合神经网络预测噪声的训练目标，所以实际中一般都用它。

有了这些准备工作，现在考虑训练 Loss.

前面一直用 $q$ 表示正向过程（加噪），而 $p$ 表示反向过程（去噪）。我们希望训练一个神经网络 $\theta$ 来近似真实分布 $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)$. 生成出 $\boldsymbol{x}$ 的概率用 $p(\boldsymbol{x})$ 表示。

训练模型的终极目标是**极大似然估计**：让生成器赋予真实数据 $x_0$ 的概率 $p_\theta(x_0)$ 尽可能大，等价于最大化：

$$\mathbb{E}_{\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)}[\log p_\theta(\boldsymbol{x}_0)]$$

需要计算 $\log p(\boldsymbol{x})$:

$$
\begin{aligned}
\log p(\boldsymbol{x}) &= \log \int p(\boldsymbol{x}_{0:T}) d\boldsymbol{x}_{1:T} \\
&= \log \int \frac{p(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0) d\boldsymbol{x}_{1:T} \\
&= \log \mathbb{E}_{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \left[ \frac{p(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \right] \\
&\geq \mathbb{E}_{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \left[ \log \frac{p(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \right]
\end{aligned}
$$

最后一行使用了琴生不等式（Jensen's Inequality）。把最后一行的右边的**负数**作为 Loss.

$$
\mathbb{E}_{\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)}[\log p_\theta(\boldsymbol{x}_0)] \geq \mathbb{E}_{\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)}\left[ \mathbb{E}_{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \left[ \log \frac{p_\theta(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \right] \right] = -L
$$

两层期望合并成对整个轨迹 $\boldsymbol{x}_{0:T} \sim q(\boldsymbol{x}_{0:T})$ 的期望，简记为 $\mathbb{E}_q$，就得到：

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

$$
\sum_{t=2}^{T} D_{\mathrm{KL}}\left( q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0) \,\|\, p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t) \right)
$$

我们上面已经知道 $q(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t,\boldsymbol{x}_0)$ 是高斯分布，均值 $\tilde{\boldsymbol{\mu}}_t$ 和方差 $\tilde{\beta}_t$ 也都有了。因此 $p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t)$ 也可以设为高斯分布，方差没有需要学习的，直接设为 $q$ 的方差，即 $\tilde{\beta}_t\mathbf{I}$. 重点就在于学习均值 $\boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t)$。

$$
p_\theta(\boldsymbol{x}_{t-1}\mid\boldsymbol{x}_t) = \mathcal{N}(\boldsymbol{x}_{t-1}; \boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t), \tilde{\beta}_t\mathbf{I})
$$