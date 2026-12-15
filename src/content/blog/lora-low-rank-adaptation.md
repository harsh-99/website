---
title: "Low-Rank Adaptation (LoRA): From Intuition to Implementation to Interview Questions"
description: "How LoRA fine-tunes LLMs with low-rank weight updates: intuition, a PyTorch implementation, PEFT on Falcon-7B, paper results and interview questions."
date: 2024-06-03
tags: ["llm", "fine-tuning", "efficient ml"]
draft: false
---
## LoRA Intuition and Basic Code

LLMs are getting larger and larger each day. Recently, Meta has announced that they are currently working on the 400B Llama 3 model. It has been really awesome to have these larger models that have more intelligence (in general) and can work on a variety of tasks. But there have been times when, for a particular use case/dataset, these off-the-shelf LLMs have not worked out as well as smaller trained models. So the next step that comes to mind of ML practitioners is to fine-tune the LLM on our dataset and check the performance. Now, here, the “larger” LLM comes back to haunt us, since training such models requires extensive hardware. Training the full model is compute and memory-intensive as well as data-intensive since they might easily overfit on our small fine-tuning dataset. Forget about the larger LLMs (order of 70B). Even smaller models with 7B parameters (not really small, though) are difficult to fine-tune because of the above constraints. This is when LoRA comes into play.

LoRA is a machine learning technique used for fine-tuning a Large Language Model (LLM) on a small dataset by adding a few sets of new parameters in the model. Before diving further, let’s understand how full model fine-tuning works. Whenever we are fine-tuning a model it’s safe to say that we are changing some weights of the model. Which can be written as

<figure>

$$
W_{new} = W + \Delta W
$$

<figcaption>Source: Author</figcaption>
</figure>

Essentially, new weights can be decomposed into the sum of old weights plus changes in the weight (**$\Delta W$**). There are many studies such as [this](https://arxiv.org/abs/1804.08838) paper, which shows that large models (e.g., LLMs) tend to have a low intrinsic dimension. In normal words, not all of these parameters are necessary (results will further prove this). One can achieve comparable performance by decomposing these weight matrices into a representation that has way fewer trainable parameters. This is what LoRA leverages. They rewrite the above equation as

<figure>

$$
W_{new} = W + A * B
$$

<figcaption>Source: Author</figcaption>
</figure>

Where A and B are matrices and $A*B$ represents matrix multiplication. Here A and B are matrices of much lower rank as compared to the original weight matrix (W). Let’s assume that W is of the shape of 100x100, and the rank is 2; in that case, shapes of A and B will be 100x2 and 2x100, respectively. Now, during full parameter fine-tuning, we will be updating $100 \times 100 = 10{,}000$ parameters where, while using LoRA, the total number of trainable parameters will be the sum of A and B i.e. $100 \times 2 + 2 \times 100 = 800$.

<figure>
  <img src="/images/blog/lora-low-rank-adaptation/03.png" alt="LoRA diagram: input x passes through the frozen pretrained weights W ∈ ℝ^(d×d) and, in parallel, through trainable low-rank matrices A = N(0, σ²) and B = 0 of rank r; the two outputs are summed into h" width="404" height="329" loading="lazy" />
  <figcaption>Source: <a href="https://arxiv.org/pdf/2106.09685">https://arxiv.org/pdf/2106.09685</a></figcaption>
</figure>

Now that we have intuition around LoRA and a core understanding of how it works, let’s look at it from an implementation angle.

The below code implements a class LoRA, which is initializing a linear layer (original weight W) and two LoRA parameters (A and B). Its forward pass is written as per the equation below.

<figure>

$$
\begin{aligned}
W_{new} &= W + A * B \\
x * W_{new} &= x * (W + A * B)
\end{aligned}
$$

<figcaption>Source: Author</figcaption>
</figure>

```python
class LoRA(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = nn.Parameter(torch.randn(in_dim, rank) * std_dev)
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x):
        lora_weight = self.A @ self.B # Get LoRA matrix
        # combine weights
        combined_weight = self.linear.weight + self.alpha*lora_weight 
        return F.linear(x, combined_weight, self.linear.bias)
```

However, we can face some challenges with this implementation since integrating this into existing models may become tricky. First, loading model weights becomes complex as the dictionary keys need adjustments. Second, rewriting code for all transformer layers to incorporate LoRA can be cumbersome.

To simplify this process, decoupling LoRA from the linear layers is a better solution. Freezing the original weights and training only the LoRA parameters (A and B) becomes straightforward, eliminating the need for extensive modifications in the model architecture. So, let’s look at how that can be done.

<figure>

$$
\begin{aligned}
W_{new} &= W + A * B \\
x * W_{new} &= x * (W + A * B) \\
x * W_{new} &= x * W + x * A * B
\end{aligned}
$$

<figcaption>Source: Author</figcaption>
</figure>

Using the distributive law, we have converted the equations as shown above and the code for the same is as follows.

```python
class LoRA(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = nn.Parameter(torch.randn(in_dim, rank) * std_dev)
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x):
        x = self.alpha * (x @ self.A @ self.B)
        return x

class LoRALinear(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)
```

Now to add LoRA parameters to a model, one can do the following.

```python
class MLP(nn.Module):
    def __init__(self, num_features, 
        hidden1, hidden2, num_labels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(num_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),

            nn.Linear(hidden2, num_labels)
        )

    def forward(self, x):
        x = self.layers(x)
        return x


model = MultilayerPerceptron(
    num_features=100,
    num_hidden_1=64,
    num_hidden_2=64, 
    num_classes=5
)

print(model)


# MultilayerPerceptron(
#   (layers): Sequential(
#    (0): Linear(in_features=100, out_features=64, bias=True)
#    (1): ReLU()
#    (2): Linear(in_features=64, out_features=64, bias=True)
#    (3): ReLU()
#    (4): Linear(in_features=64, out_features=5, bias=True)
#  )
#)

#Modifying layers to have LoRA
model.layers[0] = LoRALinear(model.layers[0], rank, alpha)
model.layers[2] = LoRALinear(model.layers[2], rank, alpha)
model.layers[4] = LoRALinear(model.layers[4], rank, alpha)
```

## Results

Now that we have an overview of LoRA and how it works, let’s try to understand how it performs empirically as compared to full parameter fine-tuning as well as adaptors and other efficient fine-tuning techniques.

LoRA is tested with different types of language model architecture, including encoder-only (RoBERTa and DeBERTa) and decoder-only (GPT-2 and GPT-3) language models. In experiments with encoder-only architectures, we see that LoRA is capable of producing results on par with or better than end-to-end finetuning, as shown in the figure below.

<figure>
  <img src="/images/blog/lora-low-rank-adaptation/06.png" alt="Table 2 from the LoRA paper: GLUE benchmark scores and trainable parameter counts for RoBERTa base, RoBERTa large and DeBERTa XXL with full fine-tuning, BitFit, adapters and LoRA" width="1390" height="984" loading="lazy" />
  <figcaption>Source: <a href="https://arxiv.org/pdf/2106.09685">https://arxiv.org/pdf/2106.09685</a></figcaption>
</figure>

When LoRA parameters are added to Generative LMs, it is evident that LoRA fine-tuning is more effective. Even with very large models, we see the same results.

<figure>
  <img src="/images/blog/lora-low-rank-adaptation/07.png" alt="Table 3 from the LoRA paper: E2E NLG Challenge scores (BLEU, NIST, METEOR, ROUGE-L, CIDEr) for GPT-2 medium and large with full fine-tuning, adapters, prefix-layer tuning and LoRA" width="1472" height="882" loading="lazy" />
  <figcaption>Source: <a href="https://arxiv.org/pdf/2106.09685">https://arxiv.org/pdf/2106.09685</a></figcaption>
</figure>

<figure>
  <img src="/images/blog/lora-low-rank-adaptation/08.png" alt="Table 4 from the LoRA paper: WikiSQL, MNLI-m and SAMSum results for GPT-3 175B with full fine-tuning, BitFit, prefix tuning, adapters and LoRA" width="1460" height="728" loading="lazy" />
  <figcaption>Source: <a href="https://arxiv.org/pdf/2106.09685">https://arxiv.org/pdf/2106.09685</a></figcaption>
</figure>

## LoRA Code

We have already seen some basic implementation of LoRA, but in this section, I just wanted to provide an overview of how we implement the same with transformers library.

In the code below, we are adding LoRA layers to the Falcon 7B model for all key, query and value parameters.

```python
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load the base model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("tiiuae/falcon-7b-instruct")
model = AutoModelForCausalLM.from_pretrained("tiiuae/falcon-7b-instruct", device_map="auto")

# Define the LoRA configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["query_key_value"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
print("Model Before LoRA-: ", model)
# Prepare the model for LoRA
model = get_peft_model(model, lora_config)
print("Model After LoRA-: ", model)
```

Output: You can check the print statements below. Notice that LoRA parameters are added with rank 8, and only for the `query_key_value` parameter.

```text
Model Before LoRA-: FalconForCausalLM(
  (transformer): FalconModel(
    (word_embeddings): Embedding(65024, 4544)
    (h): ModuleList(
      (0-31): 32 x FalconDecoderLayer(
        (self_attention): FalconAttention(
          (rotary_emb): FalconRotaryEmbedding()
          (query_key_value): FalconLinear(in_features=4544, out_features=4672, bias=False)
          (dense): FalconLinear(in_features=4544, out_features=4544, bias=False)
          (attention_dropout): Dropout(p=0.0, inplace=False)
        )
        (mlp): FalconMLP(
          (dense_h_to_4h): FalconLinear(in_features=4544, out_features=18176, bias=False)
          (act): GELUActivation()
          (dense_4h_to_h): FalconLinear(in_features=18176, out_features=4544, bias=False)
        )
        (input_layernorm): LayerNorm((4544,), eps=1e-05, elementwise_affine=True)
      )
    )
    (ln_f): LayerNorm((4544,), eps=1e-05, elementwise_affine=True)
  )
  (lm_head): Linear(in_features=4544, out_features=65024, bias=False)
)

Model After LoRA-: PeftModelForCausalLM(
  (base_model): LoraModel(
    (model): FalconForCausalLM(
      (transformer): FalconModel(
        (word_embeddings): Embedding(65024, 4544)
        (h): ModuleList(
          (0-31): 32 x FalconDecoderLayer(
            (self_attention): FalconAttention(
              (rotary_emb): FalconRotaryEmbedding()
              (query_key_value): lora.Linear(
                (base_layer): FalconLinear(in_features=4544, out_features=4672, bias=False)
                (lora_dropout): ModuleDict(
                  (default): Dropout(p=0.05, inplace=False)
                )
                (lora_A): ModuleDict(
                  (default): Linear(in_features=4544, out_features=8, bias=False)
                )
                (lora_B): ModuleDict(
                  (default): Linear(in_features=8, out_features=4672, bias=False)
                )
                (lora_embedding_A): ParameterDict()
                (lora_embedding_B): ParameterDict()
              )
              (dense): FalconLinear(in_features=4544, out_features=4544, bias=False)
              (attention_dropout): Dropout(p=0.0, inplace=False)
            )
            (mlp): FalconMLP(
              (dense_h_to_4h): FalconLinear(in_features=4544, out_features=18176, bias=False)
              (act): GELUActivation()
              (dense_4h_to_h): FalconLinear(in_features=18176, out_features=4544, bias=False)
            )
            (input_layernorm): LayerNorm((4544,), eps=1e-05, elementwise_affine=True)
          )
        )
        (ln_f): LayerNorm((4544,), eps=1e-05, elementwise_affine=True)
      )
      (lm_head): Linear(in_features=4544, out_features=65024, bias=False)
    )
  )
)
```

## Interview Questions Around LoRA

Now that we have looked at intuition, basic code, results, and implementation of LoRA for larger models, let’s see what kind of LoRA-related questions can be asked in an interview. You can also consider this as a test to check how much value you have gained from this blog so far.

1. **What is the core idea behind LoRA, and how does it differ from traditional finetuning?** Instead of updating all of the model’s parameters during finetuning, LoRA injects trainable rank decomposition matrices into each layer, leaving the pre-trained weights fixed. This helps us alleviate the need for fine-tuning the entire model as well as the need for a very large dataset for fine-tuning, so as to avoid overfitting.
2. **How does LoRA achieve a reduced number of trainable parameters compared to full finetuning?** LoRA decomposes the weight update matrix into a product of two smaller matrices (A and B). This low-rank decomposition significantly reduces the number of trainable parameters required for finetuning since only the smaller (A and B) matrices need to be optimized.
3. **Explain the purpose of the scaling factor (alpha) in LoRA.** The scaling factor alpha controls the extent to which the adapted layer’s output is allowed to influence the original output of the layer. It helps balance the importance of the pretrained model and the new task-specific adaptation. *A bonus tip here*: Empirical studies have found that usually alpha’s value should be twice as large as the rank, to get the best results.
4. **How does LoRA differ from adapter layers?** Unlike adapter layers, LoRA does not introduce non-linearities between the linear projections, and the rank-decomposition matrix is injected into an existing layer instead of being added sequentially as an extra layer. Additionally, the inference speed of a model with LoRA is comparable with its original pretrained model, whereas in the case of adapters, inference speed might vary.
5. **Why does LoRA work well despite dedicating so few parameters to finetuning?** Prior research has shown that large models tend to have a low intrinsic dimension, meaning their weight matrices are low-rank. Since the weight update derived from finetuning also has a low intrinsic rank, techniques like LoRA can effectively approximate the finetuning update with a low-rank decomposition while achieving comparable performance.
6. **How does LoRA’s performance compare to other techniques like prefix tuning or full finetuning?** Experimental results have shown that LoRA can achieve performance on par with or better than full finetuning, even with much larger models like GPT-3. LoRA’s performance is also more stable with respect to the number of trainable parameters as compared to techniques like prefix tuning.
7. **How are the LoRA matrices A and B initialized during implementation? Why are they initialized in that way?** The matrix A is initialized with random small values (scaled by the inverse square root of the rank), while the matrix B is initialized with zeros. (Check the code for this) This ensures that the initial LoRA output is zero, and the model starts with the original pretrained weights.
8. **Can you use LoRA for other models apart from Language models?** Yes, the technique is applicable and effective for various deep-learning applications. A lot of work is also being done toward employing the LoRA technique in text-to-image applications.

If you think I missed out on any probable questions, please feel free to add more questions in the comments. This will help us increase the coverage of interview questions.

I tried to cover as much information as possible on LoRA. Feel free to drop a comment if you feel that I missed something in this blog. Also, if you want to learn in more depth then please read the [paper](https://arxiv.org/abs/2106.09685) on LoRA.

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/low-rank-adaptation-lora-from-intuition-to-implementation-to-interview-questions-1461c6a81615).*
