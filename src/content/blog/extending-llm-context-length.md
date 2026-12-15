---
title: "Extending Context Length of an LLM: Intuition, Implementation & Interview Questions"
description: "How Position Interpolation, NTK-aware scaling and Dynamic NTK modify RoPE to extend an LLM's context length, with PyTorch code and interview questions."
date: 2024-07-02
tags: ["llm", "transformers"]
draft: false
---
To begin with, let’s understand the meaning of context length of a Large Language Model (LLM). A lot of people assume that the context length is equal to the maximum number of input tokens that an LLM can handle, but that is not true. The context length of an LLM is the maximum number of tokens an LLM can handle at a time. For example, if the context length of an LLM is 1024 and the length of a given input sequence is 200, then the LLM can produce a maximum of 824 tokens (1024–200) for that input sequence.

Before delving into the technicalities of extending the context length of LLMs, it is important to first understand the motivation behind the same. Many open-source models have a limited context length, such as 2048 tokens for Llama, 4096 tokens for Llama 2, 8192 tokens for Llama 3, and 8192 tokens for Mixtral. This poses a significant challenge for tasks like summarization and retrieval-augmented generation. These tasks require the model to process and understand large amounts of text in a single pass. The current context length restriction acts as a bottleneck, hindering the models’ ability to perform these tasks effectively.

While it’s tempting to say that the model is not working well on larger sequence lengths as it is trained on shorter sequences, there’s a more nuanced explanation to it. The culprit is actually positional encoding. This technique injects information about a word’s relative position within the sequence, allowing the LLM to understand the context. However, during the training of LLMs, positional encoding is applied to sequences of a limited length. This creates an issue when the LLM encounters longer sequences during inference. The model struggles to grasp the relationships between words that are further apart, leading to a rise in perplexity (uncertainty in prediction about the next word). This means that to extend the context length we need to brainstorm about our positional encoding logic.

A lot of the LLMs use Rotary Positional Embedding (RoPE) so let’s begin by looking at methods that play around with RoPE to extend context length. In case you are not familiar with RoPE, you can read [this](/blog/rotary-positional-embedding-rope/) article of mine where I have explained the intuition and code for RoPE. Going forward, I will assume that all readers have a good understanding of RoPE as it will be necessary to understand the methods.

## Position Interpolation

A direct way to increase context length from L to L′ would be to re-train the model on a larger sequence length (L′). But empirical results have shown that this approach does not yield good performance. So we look at the alternative approach of position interpolation, where instead of extrapolating positions beyond the training length, we interpolate them. It is shown that, position interpolation with a small amount of additional fine-tuning data (with a larger context), can achieve good results. But what exactly do I mean by interpolation? In position interpolation the model learns to reason about positions in between the ones it has seen during the original training. Typically in LLMs the position values vary like 0, 1, 2, 3 … , however, in the case of position interpolation, this difference of position value between consecutive tokens will reduce. For example, if we want to increase the context length from 2048 to 4096, then let’s say the original LLM (without interpolation) had position values 0,1,2,3… , 2048 for its tokens. Then, the new LLM with interpolation will have position values 0, 0.5, 1, 1.5, 2, … 2048 for its tokens. Essentially, we are reducing the difference of position value between two consecutive tokens, to fit more number of tokens (increased context) in the same maximum position value L.

<figure>
  <img src="/images/blog/extending-llm-context-length/01.png" alt="Plots of a RoPE component over token positions: the pre-trained range up to 2048, extrapolation into an unseen range up to 4096, and position interpolation squeezing 4096 positions into the pre-trained range with f'(x, m) = f(x, m/2)" width="1074" height="547" loading="lazy" />
  <figcaption>Source: <a href="https://arxiv.org/pdf/2306.15595">https://arxiv.org/pdf/2306.15595</a></figcaption>
</figure>

Mathematically speaking, in RoPE we multiply θ with the position index of the token (m), whereas in this case, we will multiply it with the position index (m) and **scaling factor** ($L/L'$).

<figure>

$$
\mathbf{f}'(\mathbf{x}, m) = \mathbf{f}\left(\mathbf{x}, \frac{mL}{L'}\right).
$$

<figcaption>Source: <a href="https://arxiv.org/abs/2306.15595">https://arxiv.org/abs/2306.15595</a></figcaption>
</figure>

Let’s look at the implementation of position interpolation on an LLM with context length 2048, and embedding dimension 1000. Comparing this code to a normal RoPE implementation, we see that only one line has changed in the forward pass. Here we divide the `position_ids` with a scaling factor of ($L'/L$).

Note that one has to fine-tune the model on a small dataset to make this approach work. The code is borrowed from [hugging face implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L123).

```python
class RotaryEmbeddingWithPositionInterpolation(nn.Module):
    def __init__(self, dim, scaling_factor=2.0, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.scaling_factor = scaling_factor
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        #in the equation the power is negative i.e. -(2i-1), so here instead we have computed the same in denominator with +ive power
        self.inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device) / self.dim))

    def forward(self, position_ids):
        # position_ids: [bs, seq_len]
        position_ids = position_ids.float() / self.scaling_factor
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        # inv_freq_expanded: [bs, dim/2, 1]
        position_ids_expanded = position_ids[:, None, :].float()
        # position_ids_expanded: [bs, 1, seq_len]
        device_type = "cuda" if torch.cuda.is_available() else "cpu" 
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            # freqs: [bs, dim/2, seq_len] --> transpose --> [bs, seq_len, dim/2]
            cos = freqs.cos()
            # cos: [bs, seq_len, dim/2]
            sin = freqs.sin()
            # sin: [bs, seq_len, dim/2]
        return cos, sin

#NOT using position interpolation, bs=2
Rope = RotaryEmbeddingWithPositionInterpolation(dim=1000, scaling_factor = 1, max_position_embeddings=2048)
position_ids = torch.arange((2048)).unsqueeze(0).repeat((2,1))
cos, sin = Rope(position_ids)

#using position interpolation, bs=2
Rope = RotaryEmbeddingWithPositionInterpolation(dim=1000, scaling_factor = 2, max_position_embeddings=2048)
position_ids = torch.arange((4096)).unsqueeze(0).repeat((2,1))
cos, sin = Rope(position_ids)
```

Now, let’s look at some key points that will help us understand the limitations of position interpolation:

- For a sinusoidal function, its frequency is directly proportional to the factor, which is multiplied to θ i.e., frequency of $\sin(2\pi \cdot 5 \cdot \theta)$ is more than that of $\sin(2\pi \cdot 1 \cdot \theta)$. We will refer to the frequency of a sinusoidal function, as frequency for the next few points.
- In Rotary Position Embeddings (RoPE), a scalar position index (m) is transformed into a higher-dimensional embedding (of dimension d). This embedding captures both high and low-frequency information through variations in a parameter (θ) across the dimension of the embedding. In this embedding, the value of θ decreases as the dimension index increases for a given token position (e.g., for $i=1 \Rightarrow \theta \approx 1$ and for $i=d/2$, $\theta \approx 10000^{-1}$). This in turn, means that the frequency decreases as the dimension index increases.

<figure>

$$
\theta_i = 10000^{-2(i-1)/d}, \quad i \in [1, 2, \ldots, d/2]
$$

<figcaption>Source: <a href="https://arxiv.org/pdf/2104.09864">https://arxiv.org/pdf/2104.09864</a></figcaption>
</figure>

- Similarly, for different position values, the position index (m) is multiplied with θ to calculate the embedding. Hence, the frequency increases with an increase in the position index value.
- **Neural Tangent Kernel (NTK)** theory suggests that deep neural networks have trouble learning high-frequency information (which in our case, is positional information) if the input dimension (d) is low. So, as per the NTK theory, if we use a scalar (1-dimension) to represent positional information (high-frequency information), then the neural network won’t be able to learn properly. Hence, we use a d-dimension embedding to represent the scalar positional information (i.e., the position index m). NTK theory also suggests that if your embedding lacks high-frequency components, then it is problematic for the neural network to learn.

In position interpolation, we multiply θ with a factor of $(m \cdot L)/L'$ instead of $m$ for a token at position ‘m’. This results in the loss of high-frequency components in the embedding because of the division by L’. According to NTK theory, this loss of high frequencies becomes more problematic with larger context lengths (larger L’). As a result, the model’s ability to perform well and capture long-range dependencies deteriorates beyond a certain limit of L’.

In essence, while position interpolation provides a good starting point, its effectiveness diminishes for very long context lengths due to limitations in how the network learns high-frequency positional information.

## NTK Aware

This is built upon the limitation of position interpolation (PI). While in PI we scale every dimension of RoPE equally by a scaling factor ($L/L'$), in NTK Aware, we try to keep high-frequency components as is and scale low-frequency components more. To do so, we try to change the value of the base (which was 10000 in the above equation). But how to change the value of base (b)? Well, we can use the fact that we want the low-frequency components to be scaled similarly to linear position interpolation, whereas we want the high-frequency components to stay constant. We saw that the low-frequency components in positional encoding are the ones with a higher dimensional index (d). So the lower frequency component with a new base (b’) should be equal to the lower frequency component of linear position interpolation.

<figure>

$$
b'^{\frac{D-2}{D}} = \frac{L}{L'} * b^{\frac{D-2}{D}}
$$

$$
b' = \left(\frac{L'}{L}\right)^{\frac{D}{D-2}} * b
$$

<figcaption>Source: Author</figcaption>
</figure>

Using the above equation, our new base (b’) can be used to scale the positional embedding accordingly.

```python
class RotaryEmbeddingWithNTKAware(nn.Module):
    def __init__(self, dim, scaling_factor=2.0, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.scaling_factor = scaling_factor
        self.max_position_embeddings = max_position_embeddings
        self.base = base * scaling_factor ** (dim / (dim-2))
        #in the equation the power is negative i.e. -(2i-1), so here instead we have computed the same in denominator with +ive power
        self.inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device) / self.dim))

    def forward(self, position_ids):
        # position_ids: [bs, seq_len]
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        # inv_freq_expanded: [bs, dim/2, 1]
        position_ids_expanded = position_ids[:, None, :].float()
        # position_ids_expanded: [bs, 1, seq_len]
        device_type = "cuda" if torch.cuda.is_available() else "cpu" 
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            # freqs: [bs, dim/2, seq_len] --> transpose --> [bs, seq_len, dim/2]
            cos = freqs.cos()
            # cos: [bs, seq_len, dim/2]
            sin = freqs.sin()
            # sin: [bs, seq_len, dim/2]
        return cos, sin

#With NTK aware, bs=2
Rope = RotaryEmbeddingWithNTKAware(dim=1000, scaling_factor = 2, max_position_embeddings=2048)
position_ids = torch.arange((4096)).unsqueeze(0).repeat((2,1))
cos, sin = Rope(position_ids)
```

The NTK Aware method performs better than PI for extending the context length, even without fine-tuning.

## Dynamic NTK

In the NTK Aware method, we change the base (b) at the time of initializing position embedding. The assumption there is that we will encounter sequences that exceed the training context length (L). However, in many applications, sequence lengths can vary significantly during usage. For instance, autoregressive generation often involves multiple forward passes with sequence length increasing by 1 in each step. In such cases, a dynamic approach becomes beneficial. The key idea of a dynamic approach is that, instead of pre-defining a single scaling factor based on a fixed extended context length (L’), we can calculate the factor according to the current sequence length.

Note: So far in the code implementation, I have assumed that we are calculating the positional embeddings in one go, but usually, that’s not how it’s done. During each auto-regressive token generation, we call the RoPE forward pass. In the code below, assume that the `position_ids` is present till the current sequence length.

```python
def forward(self, position_ids):
    #check the current seq length
    seq_len = torch.max(position_ids) + 1
    # is seq length is bigger than context length (L)
    if seq_len > self.max_position_embeddings:
        # update the base
        self.base = self.base * (
          (self.scaling_factor * seq_len / self.max_position_embeddings) - (self.scaling_factor - 1)
        ) ** (self.dim / (self.dim - 2))
        # calculate inv_freq with new base
        self.inv_freq = 1.0 / (
          self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(x.device) / self.dim)
        )
    inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
    # inv_freq_expanded: [bs, dim/2, 1]
    position_ids_expanded = position_ids[:, None, :].float()
    # position_ids_expanded: [bs, 1, seq_len]
    device_type = "cuda" if torch.cuda.is_available() else "cpu" 
    with torch.autocast(device_type=device_type, enabled=False):
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        # freqs: [bs, dim/2, seq_len] --> transpose --> [bs, seq_len, dim/2]
        cos = freqs.cos()
        # cos: [bs, seq_len, dim/2]
        sin = freqs.sin()
        # sin: [bs, seq_len, dim/2]
    return cos, sin
```

## Interview Questions

- What is the intuition behind the Position Interpolation approach for extending context length? Why does this method involve interpolating positions instead of extrapolating them? What are the potential drawbacks of this approach, especially for significantly longer sequences?
- What does the NTK theory state about deep neural networks in regard to positional embeddings?
- Explain how the frequency changes in RoPE as the dimension index increases.
- How is the base parameter changed in the NTK-aware method to ensure that high-frequency components have minimal changes as compared to low-frequency components?
- Describe in detail how dynamic NTK is the best of both worlds, i.e., when the sequence length during inference is small or large.
- What will happen when I do inference with a smaller sequence length ($l < L$), on a fine-tuned LLM model with extended context length (L’) using Position interpolation? → The performance of the new model will be worse than the original model because in position interpolation, there is a loss of high-frequency details. These high-frequency components are essential for a model in order to resolve tokens that are both very similar and very close together.
- Compare position interpolation and NTK-aware methods.

## Conclusion

We looked at many interesting algorithms that could be used to extend the context length of an LLM. However, this field definitely has scope for more research as we see more breakthroughs in the LLM world. Stay tuned to my blogs to learn more about state-of-the-art topics. Feel free to drop a comment if you feel that I missed something in this blog.

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/extending-context-length-of-an-llm-intuition-implementation-interview-questions-d830034f1ac9).*
