---
title: "Rotary Positional Embedding (RoPE): Motivation and Code Implementation"
description: "Why absolute positional embeddings fall short, how RoPE rotates query and key vectors to encode relative position, and a PyTorch implementation."
date: 2024-06-13
tags: ["llm", "transformers"]
draft: false
---
Positional embedding plays a crucial role in transformer models by helping them distinguish the order of tokens in a sequence/sentence. Without positional embedding, a transformer model would treat the sentences ‘My name is Harsh’ and ‘Harsh Name is My’ as identical since it only considers the words themselves and not their positions. This blog post assumes that the reader has a basic understanding of transformer models, tokens, and embeddings.

<figure>
  <img src="/images/blog/rotary-positional-embedding-rope/01.png" alt="Transformer architecture diagram from 'Attention Is All You Need', with positional encoding added to the input and output embeddings before the encoder and decoder stacks" width="796" height="1030" loading="lazy" />
  <figcaption>Source: <a href="https://arxiv.org/pdf/1706.03762">https://arxiv.org/pdf/1706.03762</a></figcaption>
</figure>

In this blog, I will highlight the problems with absolute positional embedding and how Rotary Positional Embedding is introduced to overcome the same. I will also include the implementation for RoPE and will end the blog with some questions which you can go through for either interview preparations or to ensure that you have understood this blog nicely.

## Absolute Positional Embedding

The absolute sinusoidal positional embedding is added to the input token embeddings as shown in figure above. It is calculated using a series of sinusoidal functions with different frequencies, using the formula provided.

$$
PE_{(pos,2i)} = \sin\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)
$$

$$
PE_{(pos,2i+1)} = \cos\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)
$$

Here the $pos$ represents the token position, $d_{model}$ represents the embedding dimension of model, $i$ is the dimension index varying from $(0, 1, 2, \ldots, d_{model}/2 - 1)$. The positional embedding has the same dimension as the model ($d_{model}$) and for a given position it can be calculated as follows.

```python
def get_sinusoidal_positional_encoding(position, embed_dim, device):

    """
    Compute the sinusoidal positional encoding vector.

    Args:
        position (int): Position of the token in the sequence.
        embed_dim (int): Embedding dimension.
        device (torch.device): Device to place the computed tensor.
    Returns:
        torch.Tensor: Positional encoding vector of shape (1, embed_dim).
    """
    # Initialize a tensor of shape (1, embed_dim) with zeros
    positional_encoding = torch.zeros(1, embed_dim, device=device)
    # Create a tensor of shape (1,) with the position value
    pos = torch.tensor([position], dtype=torch.float32, device=device)
    # Compute the div_term tensor
    div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / embed_dim))
    # Compute the sinusoidal positional encoding for even dimensions
    positional_encoding[0, 0::2] = torch.sin(pos * div_term)
    # Compute the sinusoidal positional encoding for odd dimensions
    positional_encoding[0, 1::2] = torch.cos(pos * div_term)

    return positional_encoding
```

That’s all fair and good, but what is the problem with this type of positional embedding?

- As the sequence length increases, the sinusoidal positional embedding vectors become increasingly similar, making it harder for the model to distinguish between positions since we are using absolute positional embedding. This can lead to performance degradation for tasks involving very long sequences.
- Furthermore, absolute positional embedding encodes the absolute position of each token in the sequence but fails to capture the relative positional information between tokens. This relative positional information is crucial for capturing long-range dependencies and structural patterns in the data.

## Rotary Positional Embedding (RoPE)

The main motivation of Rotary positional embedding was to provide positional embedding which incorporates relative distance between the tokens. RoPE takes advantage of dot product between query and key during self attention computation to do the same. So basically they want to do the following

<figure>

$$
\text{Dot product}(f_q(x_m, m), f_k(x_n, n)) = g(x_m, x_n, m-n)
$$

<figcaption>Source: Author</figcaption>
</figure>

While computing the dot product between query ($f_q$) and key ($f_k$) of tokens at position $m$ and $n$, the resultant should be a function of embeddings at position $m$ ($x_m$) and $n$ ($x_n$) and relative distance ($m-n$) between the two tokens. For the purpose of understanding the concept easily, let’s assume that the dimension of embedding vector is 2 as we are more familiar with 2D plane.

In 2D polar plane, one can rotate a vector by $\theta$ by multiplying it with $e^{i\theta}$. Here’s a good [video](https://youtu.be/b8maGEyoRjo) detailing about the same. A visualisation is shown in GIF, when we multiply blue vector with $e^{i\pi/3}$ then it will rotate and come at position of red vector.

<figure>
  <img src="/images/blog/rotary-positional-embedding-rope/05.gif" alt="Animated 2D plot of a blue vector starting along the x-axis and rotating by π/3 to the position of a red vector" width="640" height="480" loading="lazy" />
  <figcaption>Source: Author</figcaption>
</figure>

Authors also use the same concept to come up with their solution. They rotate the query and key vector by an angle that is proportional to the token position. When we do that, the dot product will be proportional to the relative distance between them, replicating the desired response as mentioned above. Mathematically if the query and key vectors are defined as following

<figure>

$$
f_q(x_m, m) = (W_q x_m) e^{im\theta}
$$

$$
f_k(x_n, n) = (W_k x_n) e^{in\theta}
$$

<figcaption>Source: <a href="https://arxiv.org/pdf/2104.09864">https://arxiv.org/pdf/2104.09864</a></figcaption>
</figure>

Then the dot product between the two could be written as following which is proportional to relative distance between the token.

<figure>

$$
g(x_m, x_n, m-n) = \operatorname{Re}\left[(W_q x_m)(W_k x_n)^* e^{i(m-n)\theta}\right]
$$

<figcaption>Source: <a href="https://arxiv.org/pdf/2104.09864">https://arxiv.org/pdf/2104.09864</a></figcaption>
</figure>

Using Euler's formula we can define the resulting query and key embedding as following:

$$
f_q(x_m, m) =
\begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix}
\begin{pmatrix} \mathrm{W}_q^{(11)} & \mathrm{W}_q^{(12)} \\ \mathrm{W}_q^{(21)} & \mathrm{W}_q^{(22)} \end{pmatrix}
\begin{pmatrix} \mathrm{x}_m^{(1)} \\ \mathrm{x}_m^{(2)} \end{pmatrix}
$$

$$
f_k(x_n, n) =
\begin{pmatrix} \cos n\theta & -\sin n\theta \\ \sin n\theta & \cos n\theta \end{pmatrix}
\begin{pmatrix} \mathrm{W}_k^{(11)} & \mathrm{W}_k^{(12)} \\ \mathrm{W}_k^{(21)} & \mathrm{W}_k^{(22)} \end{pmatrix}
\begin{pmatrix} \mathrm{x}_n^{(1)} \\ \mathrm{x}_n^{(2)} \end{pmatrix}
$$

The first matrix is also called the rotation matrix, which here is rotating the vanilla query and key embedding by $m\theta$ and $n\theta$, respectively. The above equations might look scary at first, but believe me once you have got the intuition that multiplying with $e^{i\theta}$ results in vector rotation, things will become much easier.

But all of the derivation we have done so far, works well in the case of 2 dimensions. How do we extend this to higher dimensions as we know that current LLMs have embedding sizes of the order of 1k or more? For that, authors propose to break the resulting query/key vector into chunks of 2 and rotate each of them at different frequencies i.e. let’s say if the dimension of query embedding is 512, then the vector corresponding to the first two scalars will rotate at frequency 1 while vector corresponding to next two scalars will rotate at frequency 2 whereas the vector corresponding to last two scalars (at index 510 and 511) will rotate at frequency 256. So, the above resultant rotation matrix can be written as

<figure>

$$
\boldsymbol{R}^d_{\Theta,m} =
\begin{pmatrix}
\cos m\theta_1 & -\sin m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_1 & \cos m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_2 & -\sin m\theta_2 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_2 & \cos m\theta_2 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d/2} & -\sin m\theta_{d/2} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d/2} & \cos m\theta_{d/2}
\end{pmatrix}
$$

<figcaption>Source: <a href="https://arxiv.org/pdf/2104.09864">https://arxiv.org/pdf/2104.09864</a></figcaption>
</figure>

As you can see in the above matrix, all the entries in row 1 and row 2 are 0 except for the first two columns. This will result in multiplication with the values of the query/key embedding present at 1st and 2nd position only. Likewise, row 3 and row 4 have all values 0 except at columns 3 and 4, resulting in multiplication only with the 3rd and 4th position of the query/key embedding. Also, check that the value of θ is changing after every 2 rows, signifying different frequencies for different indexes of embedding dimensions.

<figure>

$$
\theta_i = 10000^{-2(i-1)/d}, \quad i \in [1, 2, \ldots, d/2]
$$

<figcaption>Source: <a href="https://arxiv.org/pdf/2104.09864">https://arxiv.org/pdf/2104.09864</a></figcaption>
</figure>

Just for clarification, the value of θ is changing along the dimension as well as along the position. Along the dimension, it’s changing as per the above equation, and along the position, it’s changing by the factor of the positional index.

## Code

Now, we will start working on the implementation for rotary positional embedding. But before that, let’s discuss one last thing that might make implementation easier for us. In the above rotation matrix, we can see that there are a lot of zeros, and it might not make sense to create a huge matrix of size (d, d) and then multiply it with a query vector. It will be better if we can optimize it in some way to make our implementation easier, and that’s what the below equation does. This is the same matrix multiplication but written in a more optimized way.

<figure>

$$
\boldsymbol{R}^d_{\Theta,m}\boldsymbol{x} =
\begin{pmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \\ \vdots \\ x_{d-1} \\ x_d \end{pmatrix}
\otimes
\begin{pmatrix} \cos m\theta_1 \\ \cos m\theta_1 \\ \cos m\theta_2 \\ \cos m\theta_2 \\ \vdots \\ \cos m\theta_{d/2} \\ \cos m\theta_{d/2} \end{pmatrix}
+
\begin{pmatrix} -x_2 \\ x_1 \\ -x_4 \\ x_3 \\ \vdots \\ -x_d \\ x_{d-1} \end{pmatrix}
\otimes
\begin{pmatrix} \sin m\theta_1 \\ \sin m\theta_1 \\ \sin m\theta_2 \\ \sin m\theta_2 \\ \vdots \\ \sin m\theta_{d/2} \\ \sin m\theta_{d/2} \end{pmatrix}
$$

<figcaption>Source: <a href="https://arxiv.org/pdf/2104.09864">https://arxiv.org/pdf/2104.09864</a></figcaption>
</figure>

I have borrowed the code from [huggingface implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/roformer/modeling_roformer.py). However, I will break the code in smaller components so that it’s easier to understand as well as add explanations as per the need.

First, let’s implement rotary embedding initialization code. So here, we will create all the values of θ using the equation given above, which will then be used in the forward function.

```python
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        #in the equation the power is negative i.e. -(2i-1), so here instead we have computed the same in denominator with +ive power
        self.inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device) / self.dim))
```

Now in forward pass, we will compute the corresponding sin and cosine embedding for each position of token.

```python
@torch.no_grad()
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
```

The shape of output along the last axis of the above function is of shape dim/2, and it only contains sin and cosine of $\theta_1$, $\theta_2$, till $\theta_{d/2}$. Now, we will write one more function that actually applies this rotary embedding to query and key embedding. In the below implementation, we are assuming that the number of heads (as part of self-attention) is 1 and is not considered as extra dimension.

```python
def apply_rotary_position_embeddings(sin, cos, query_layer, key_layer):
    # sin: [batch_size, sequence_length, embed_size_per_head//2]
    # cos: [batch_size, sequence_length, embed_size_per_head//2]
    # query_layer: [batch_size, sequence_length, embed_size_per_head]
    # key_layer: [batch_size, sequence_length, embed_size_per_head]


    # sin [θ0,θ1,θ2......θd/2-1] -> sin_pos [θ0,θ0,θ1,θ1,θ2,θ2......θd/2-1,θd/2-1]
    sin_pos = torch.stack([sin, sin], dim=-1).reshape((sin.shape[0], sin.shape[1], sin.shape[2]*2))
    # sin_pos: [batch_size, sequence_length, embed_size_per_head]

    # cos [θ0,θ1,θ2......θd/2-1] -> cos_pos [θ0,θ0,θ1,θ1,θ2,θ2......θd/2-1,θd/2-1]
    cos_pos = torch.stack([cos, cos], dim=-1).reshape((cos.shape[0], cos.shape[1], cos.shape[2]*2))
    # cos_pos: [batch_size, sequence_length, embed_size_per_head]

    # rotate_half_query_layer [-q1,q0,-q3,q2......,-qd-1,qd-2]
    rotate_half_query_layer = torch.stack([-query_layer[..., 1::2], query_layer[..., ::2]], dim=-1).reshape_as(
        query_layer
    )
    query_layer = query_layer * cos_pos + rotate_half_query_layer * sin_pos

    # rotate_half_key_layer [-k1,k0,-k3,k2......,-kd-1,kd-2]
    rotate_half_key_layer = torch.stack([-key_layer[..., 1::2], key_layer[..., ::2]], dim=-1).reshape_as(key_layer)
    key_layer = key_layer * cos_pos + rotate_half_key_layer * sin_pos
    return query_layer, key_layer
```

## Questions

- Explain the motivation behind introducing Rotary Positional Embedding (RoPE) and how it differs from the traditional sinusoidal positional encoding.
- Tell the equations used in RoPE to compute the rotated query and key vectors, starting from the basic premise of capturing relative positional information through vector rotations.
- Describe the significance of using the complex exponential function ($e^{i\theta}$) in the RoPE formulation and its connection to vector rotations in the 2D plane.
- How does the rotation work for a higher dimensional embedding (more than 2 dimensions), given $e^{i\theta}$ leads to rotation of a 2D vector?
- Is having a different frequency of rotation for high-dimension embedding helpful? → I will answer this further in my upcoming blogpost about manipulating RoPE embedding for increasing context length.

If you think I missed out on any probable questions, please feel free to add more questions in the comments. This will help us increase the coverage of interview questions.

I tried to cover as much information as possible on RoPE. Feel free to drop a comment if you feel that I missed something in this blog. Also, if you want to learn in more depth then please read the [paper](https://arxiv.org/pdf/2104.09864).

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/rotary-positional-embedding-rope-motivation-and-implementation-ac221926e7df).*
