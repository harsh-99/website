---
title: "Making LLMs Lighter: A deep dive into LLM quantization with Code"
description: "How LLM.int8() and GPTQ quantize large language models: outliers, vector-wise and mixed-precision quantization, and Hessian-based GPTQ, with code."
date: 2025-02-24
tags: ["llm", "quantization", "efficient ml"]
draft: false
---
The “Large language model” itself says Large so needless to say these models have a large number of model parameters. In my [previous blog](/blog/fp32-to-int8-quantization/), we explored different data types for representing numbers and some basic quantization techniques such as Absmax and Zero-point. In this blog, I will introduce more nuanced approaches which are commonly employed for quantizing LLMs. For this blog I will assume that readers have basic understanding of quantization, if not I recommend going through my [previous blog](/blog/fp32-to-int8-quantization/) first. Before we delve into the algorithms, let’s first understand the problem of outliers.

## Outlier

Imagine that you have a vector with the following values:

<figure>
  <img src="/images/blog/llm-quantization-llm-int8-gptq/01.png" alt="A vector of seven values: 0.2, 0.4, 0.8, -0.1, -0.9, -0.5 and 200, where 200 is an outlier" width="421" height="61" loading="lazy" />
  <figcaption>Image by Author</figcaption>
</figure>

Here, 200 is clearly an outlier. With quantization algorithms, such as absmax and zero-point, wherein you divide by the maximum value we can see how such an outlier can disproportionately scale down the entire vector, effectively pushing most values to zero. This is an issue since a single outlier can reduce the precision for all other values. But discarding these outlier features is not an option, as they may contain important information crucial for the model’s performance. Why am I bringing the topic of outlier now? Because it has been observed that the outlier problem becomes prominent when we deal with larger models. So when quantizing LLMs we need to take care of these outliers as well to maintain model performance.

## LLM.int8()

This method is one of the easiest and most frequently used methods for quantizing an LLM. This approach relies on two key techniques 1) vector-wise quantization 2) mixed precision decomposition. Let’s understand vector wise quantization first. In Absmax quantization we calculate maximum value from the entire tensor and use it as scaling factor to quantize all the elements, as shown below.

$$
X_{quant} = \left(\frac{X}{max(|X|)} * 127\right)
$$

However, as we discussed, this approach struggles with **outliers** — a single large value can shrink the precision of all other elements. In vector wise quantization instead of taking maximum from entire tensor, we take maximum from each row. Each row is then quantized using its corresponding maximum value. This vector wise quantization handles the problem of outlier partially by ensuring that one extreme value present in a row does not affect scaling of other rows.

<figure>
  <img src="/images/blog/llm-quantization-llm-int8-gptq/03.png" alt="Vector-wise quantization in LLM.int8(): row-wise scales C_x for X and column-wise scales C_w for W, Int8 quantization of both, an Int8 matmul with Int32 output, and dequantization by C_x ⊗ C_w divided by 127*127" width="716" height="166" loading="lazy" />
  <figcaption>Image from <a href="https://arxiv.org/pdf/2208.07339">https://arxiv.org/pdf/2208.07339</a></figcaption>
</figure>

$C_x$ represents row-wise scale factor for input, likewise $C_w$ represents column-wise scale factor for weights. We first calculate $C_x$ and $C_w$ and use them to quantize the input and weight respectively. Then we perform matrix multiplication, which gives the output in INT32 format. Why INT32 if both the inputs are INT8? Because during matrix multiplication, we multiply values and then take sum, so to ensure that overflow does not happen we use INT32 format. After multiplication, we de-quantize the output by using $C_x$ and $C_w$.

Apart from vector wise quantization, authors of LLM.int8() paper noticed that some of the input features have large magnitude, are crucial for model performance and require high precision quantization. To handle such features, the matrix multiplication for such features happens in 16-bit floating point operations.

<figure>
  <img src="/images/blog/llm-quantization-llm-int8-gptq/04.png" alt="LLM.int8() overview: outlier columns of X and the matching rows of W are multiplied in FP16, the regular values go through 8-bit vector-wise quantization, and the two outputs are added" width="987" height="381" loading="lazy" />
  <figcaption>Image from <a href="https://arxiv.org/pdf/2208.07339">https://arxiv.org/pdf/2208.07339</a></figcaption>
</figure>

So as you can see from the figure above, we first decompose small and large magnitude features present in input. For small magnitude, we perform vector-wise quantization and for larger magnitude we perform calculation in 16 bit. Finally we combine both the features by doing the sum.

### Code Implementation

Following is the implementation of what we discussed so far.

```python
import torch

def llm_int8_quantization(input_tensor: torch.Tensor, 
                          weights: torch.Tensor, 
                          alpha: float) -> torch.Tensor:
    """
    Quantizes the input and weight matrices using a mixed-precision scheme:
      - Small magnitude features (columns where the max absolute value is <= alpha)
        are quantized using vector-wise (row-wise for input and column-wise for weights)
        quantization.
      - Large magnitude features (columns with max abs > alpha) are computed in float16.
    The results are then summed to obtain the final output.
    
    Args:
        input_tensor (torch.Tensor): Input tensor of shape (sequence_length, feature_dim)
        weights (torch.Tensor): Weight matrix of shape (feature_dim, output_dim)
        alpha (float): Threshold to distinguish between small and large magnitude columns.
        
    Returns:
        torch.Tensor: Output tensor of shape (sequence_length, output_dim)
    """
    # Determine which columns (features) are "small" vs. "large"
    max_abs_per_col = torch.max(torch.abs(input_tensor), dim=0).values
    small_mask = max_abs_per_col <= alpha
    large_mask = max_abs_per_col > alpha
    print(small_mask)
    print(large_mask)

    # Split the input and weight matrices accordingly
    input_small = input_tensor[:, small_mask]         
    weights_small = weights[small_mask, :]            

    input_large = input_tensor[:, large_mask]         
    weights_large = weights[large_mask, :]            
    
    # For the input: perform row-wise quantization.
    # Compute the row-wise (per sample) scale factor for the small features.
    scale_input = torch.max(torch.abs(input_small), dim=1, keepdim=True).values  # Shape: (sequence_length, 1)
    print(f"Scale input: {scale_input.shape}")
    scale_input[scale_input == 0] = 1.0
    input_small_quant = torch.round((input_small / scale_input) * 127).to(torch.int8)
    print(f"Input Small: {input_small_quant.shape}")

    # For the weights: perform column-wise quantization.
    scale_weights = torch.max(torch.abs(weights_small), dim=0, keepdim=True).values  # Shape: (1, output_dim)
    scale_weights[scale_weights == 0] = 1.0
    weights_small_quant = torch.round((weights_small / scale_weights) * 127).to(torch.int8)
    print(f"Weight Small: {weights_small_quant.shape}")

    # Matrix multiplication with quantized values.
    result_small_int32 = torch.matmul(input_small_quant.to(torch.int32),
                                        weights_small_quant.to(torch.int32))
    # Dequantize: the effective scale is the product of the input and weight scales,
    result_small = result_small_int32.to(torch.float32) * (scale_input * scale_weights / (127 * 127))
    print(f"Result Small: {result_small.shape}")
    
    # Processing for Large Features 
    # For columns with large magnitude, we use float16 for higher precision.
    input_large_fp16 = input_large.to(torch.float16)
    print(f"Input large: {input_large_fp16.shape}")
    weights_large_fp16 = weights_large.to(torch.float16)
    print(f"Weight large: {weights_large_fp16.shape}")
    result_large = torch.matmul(input_large_fp16, weights_large_fp16).to(torch.float32)
    
    # Combine the Results 
    output = result_small + result_large
    return output

if __name__ == "__main__":
    # Dummy data: a sequence_length of 4 with 10 features and a weight matrix for 5 output neurons.
    sequence_length, feature_dim, output_dim = 4, 10, 5
    torch.manual_seed(0)
    input_tensor = torch.randn(sequence_length, feature_dim)
    weights = torch.randn(feature_dim, output_dim)
    alpha = 1.5  # Threshold for distinguishing large vs. small magnitude features
    output = llm_int8_quantization(input_tensor, weights, alpha)
    output_complete = torch.matmul(input_tensor, weights)
    #compute MSE b/w output and output_compelete
    mse = torch.mean((output - output_complete) ** 2)
    print("MSE: ", mse)
```

```text
#output for above
tensor([ True, False,  True, False,  True,  True,  True, False, False, False])
tensor([False,  True, False,  True, False, False, False,  True,  True,  True])
Scale input: torch.Size([4, 1])
Input Small: torch.Size([4, 5])
Weight Small: torch.Size([5, 5])
Result Small: torch.Size([4, 5])
Input large: torch.Size([4, 5])
Weight large: torch.Size([5, 5])
MSE:  tensor(1.5778e-05)
```

In practice, you would not use this implementation. It was just for understanding. For practical purposes, bitsandbytes library has come to save everyone, it takes two arguments load_in_8_bit and alpha. I have printed out the memory requirement for both the models and you can see how the requirement dropped to 1/3rd. (it’s not 1/4 since we are keeping some weights in original format as well).

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
torch.manual_seed(0)

device = 'cpu'

# Load model and tokenizer
model_id = 'gpt2'
model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Print model size
print(f"Model size: {model.get_memory_footprint():,} bytes")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

quantization_config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)

model_int8 = AutoModelForCausalLM.from_pretrained(model_id,
                                             device_map='auto',
                                            quantization_config=quantization_config
                                             )
print(f"Model size Quantized: {model_int8.get_memory_footprint():,} bytes")
```

```text
Model size: 510,342,192 bytes
Model size Quantized: 176,527,896 bytes
```

## GPTQ Algorithm

So far our focus was to convert model weights into INT8 format. With GPTQ, we take it a step further and aim to represent weights in INT4 format. In GPTQ, we do layer-by-layer quantization, with zero-point quantization. However, instead of blindly applying zero-point quantization to all weights present in layer, we optimize the following formula.

$$
\operatorname{argmin}_{\widehat{\mathbf{W}}} ||\mathbf{W}\mathbf{X} - \widehat{\mathbf{W}}\mathbf{X}||_2^2
$$

<p class="caption">Objective from the <a href="https://arxiv.org/pdf/2210.17323">GPTQ paper</a></p>

Where $w$ is original model parameter and $\hat{w}$ represents quantized weights. So essentially we are trying to minimize the error between the output of layer with quantized and original weights.

### Hessian Matrix

For this minimization, we compute the Hessian matrix, which is simply the second order derivative of this error function. Once we have the Hessian, we calculate the inverse of the Hessian which is used to determine how sensitive model parameters (weights) are to perturbations. How? Well if Hessian is large then loss function is highly curved which means small weight changes cause a large loss increase. Hence if Hessian Inverse is large, then loss function is flat in that direction so change in weights will have less effect. If Hessian Inverse is small, then loss function is not flat in that direction so change in weights will have more impact. Ideally we would want to change those weights more which have large Hessian inverse compared to weights with smaller Hessian inverse.

In GPTQ, the Hessian is computed using an approximation. It approximates the Hessian using a low-rank approximation technique. The key idea is:

$$
H+=\frac{2}{n}XX^T
$$

where $X$ is activation vector i.e. output of the layer. I have written below sample code to compute the Hessian as per GPTQ. If you want to look at their original implementation check [this](https://github.com/IST-DASLab/gptq/blob/main/gptq.py#L32).

**Code Implementation**

```python
import torch

class HessianApproximator:
    def __init__(self, hidden_dim):
        """
        Initialize Hessian approximation matrix H.
        Args:
        - hidden_dim (int): Size of the input activation vectors.
        """
        self.H = torch.zeros(hidden_dim, hidden_dim)  # Initialize Hessian approx
        self.nsamples = 0  # Track number of samples seen

    def update(self, activations):
        """
        Update the Hessian approximation using a batch of activations.
        Args:
        - activations (torch.Tensor): Shape (batch_size, hidden_dim)
        """
        batch_size = activations.shape[0]

        # Normalize activation input
        scale = torch.sqrt(torch.tensor(2.0 / (self.nsamples + batch_size)))
        activations = scale * activations.float()

        # Compute outer product
        self.H *= self.nsamples / (self.nsamples + batch_size)  # Decay old information
        self.H += activations.T @ activations  # Accumulate new information

        # Update sample count
        self.nsamples += batch_size

    def get_hessian(self):
        """
        Returns the approximated Hessian matrix.
        """
        return self.H

# Example Usage
hidden_dim = 128  # Example hidden size
hessian_approx = HessianApproximator(hidden_dim)

# Simulated activations (batch of size 32)
for _ in range(10):  # Simulate 10 batches
    activations = torch.randn(32, hidden_dim)  # Random activations
    hessian_approx.update(activations)
print(hessian_approx.get_hessian())
```

### Quantization

With this background, let’s understand how quantization is done. Assume we have a weight matrix (**W**) of shape [10, 100]. We will first quantize the first column ($w_1$) of the weight using zero-point quantization.

$$
\mathbf{q}_i = \text{Quantize}(\mathbf{w}_i)
$$

where $i = 1$, when we are quantizing the first column. Then we will compute the quantization error ($e_1$) by subtracting the weight and quantized output ($w_1 - q_1$) and divide it with the corresponding inverse Hessian value ($d$) for that direction i.e. column vector.

$$
\mathbf{e}_i = \frac{\mathbf{w}_i - \mathbf{q}_i}{H^{-1}_{i,i}}
$$

Once we have quantization error, we update the rest of the weights i.e. second column onwards by adding the product of Hessian inverse value of that column and quantization error.

$$
\mathbf{w}_j = \mathbf{w}_j - H^{-1}_{i,j}\mathbf{e}_i, \quad \forall j > i
$$

This way, we are focusing on two things. 1) During quantizing the column, if inverse Hessian is small i.e. the weights are important in that case we would want that the error corresponding to them should be zeroed out during further quantization. 2) While updating the rest of the weight, if their Hessian inverse value is small we would want to update them less.

**Code Implementation**

This is a raw implementation of what we discussed. This is not something which is generally used for practical purposes, but it’s good to see the code to gauge a better understanding of things.

```python
def iterative_quantization(layer, H, device='cpu'):
    """
    Args:
        layer (torch.nn.Module): The layer to be quantized. Its weight is expected to be 2D 
                                 with shape (out_features, in_features).
        H (torch.Tensor): Approximated Hessian matrix (in_features x in_features).
        device (str or torch.device): Device for computations (e.g., 'cpu' or 'cuda').
    
    Returns:
        torch.nn.Module: The same layer with its weights quantized.
    """
    # Clone and convert the weight matrix to float.
    W = layer.weight.data.clone().float()  # Shape: (out_features, in_features)
    # Handle potential "dead" weights by zeroing out columns where the Hessian diagonal is zero.
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    # Compute the inverse Hessian for error compensation.
    Hinv = compute_hessian_inverse(H)
    
    # Prepare an empty tensor for storing quantized weights.
    Q = torch.zeros_like(W)
    
    # Number of columns (i.e., in_features)
    n_cols = W.shape[1]
    
    # Iteratively quantize each column.
    for i in range(n_cols):
        # Get the current weight column.
        w = W[:, i]
        
        # Quantize the column using the provided quantizer.
        q = zero_point_quantization(w)
        Q[:, i] = q
        
        # Use the Hessian inverse to compute a sensitivity factor.
        d = Hinv[i, i]
        
        # Compute the quantization error (scaled by the sensitivity).
        error = (w - q) / d
        
        # Adjust subsequent columns based on error compensation.
        if i < n_cols - 1:
            # Hinv[i, i+1:] is a row vector containing sensitivity info for later columns.
            compensation = error * Hinv[i, i+1:]
            # Subtract the compensation from all subsequent columns.
            W[:, i+1:] = W[:, i+1:] - compensation.unsqueeze(0)
    
    # Print the quantized weight shape for verification.
    print("Quantized weight shape:", Q.shape)
```

I would not say that we have covered the entire GPTQ algorithm so far, as there are more optimizations which are done in the paper. But the explanation so far covers its core working. You can read about additional optimizations in the [paper](https://arxiv.org/pdf/2210.17323).

**Code Implementation**

Now we will see, how you can implement the same using transformers library which is commonly preferred for practical use cases.

```python
import random

from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from datasets import load_dataset
import torch
from transformers import AutoTokenizer


# Define base model and output directory
model_id = "gpt2"
out_dir = model_id + "-GPTQ"

# Load quantize config, model and tokenizer
quantize_config = BaseQuantizeConfig(
    bits=4,
    group_size=128,
    damp_percent=0.01,
    desc_act=False,
)
model = AutoGPTQForCausalLM.from_pretrained(model_id, quantize_config)
tokenizer = AutoTokenizer.from_pretrained(model_id)


# Load data and tokenize examples
n_samples = 1024
data = load_dataset("allenai/c4", data_files="en/c4-train.00001-of-01024.json.gz", split=f"train[:{n_samples*5}]")
tokenized_data = tokenizer("\n\n".join(data['text']), return_tensors='pt')

# Format tokenized examples
examples_ids = []
for _ in range(n_samples):
    i = random.randint(0, tokenized_data.input_ids.shape[1] - tokenizer.model_max_length - 1)
    j = i + tokenizer.model_max_length
    input_ids = tokenized_data.input_ids[:, i:j]
    attention_mask = torch.ones_like(input_ids)
    examples_ids.append({'input_ids': input_ids, 'attention_mask': attention_mask})

# Quantize with GPTQ
model.quantize(
    examples_ids,
    batch_size=1,
    use_triton=True,
)

# Save model and tokenizer
model.save_quantized(out_dir, use_safetensors=True)
tokenizer.save_pretrained(out_dir)
```

### Comparing the Models

Now that we have quantized the model, we would want to compare their performance as well. For the purpose of comparing the different models (in this case quantized LLMs), we will be using perplexity. Perplexity can be interpreted as “the average branching factor of the language model.” Lower perplexity means the model is more confident in its predictions, while higher perplexity means the model is more uncertain. So lower the better!

```python
def calculate_perplexity(model, text):
    # Encode the text
    encodings = tokenizer(text, return_tensors='pt').to(device)
    # Define input_ids and target_ids
    input_ids = encodings.input_ids
    target_ids = input_ids.clone()
    with torch.no_grad():
        outputs = model(input_ids, labels=target_ids)
    # Loss calculation
    neg_log_likelihood = outputs.loss
    # Perplexity calculation
    ppl = torch.exp(neg_log_likelihood)
    return ppl

ppl = calculate_perplexity(model, text)
ppl_gptq = calculate_perplexity(model_gptq, text_gptq)
ppl_int8 = calculate_perplexity(model_int8, text_int8)

print(f"Original Model perplexity: {ppl.item():.2f}")
print(f"INT8 perplexity:    {ppl_int8.item():.2f}")
print(f"GPTQ perplexity:  {ppl_gptq.item():.2f}")
```

```text
#output from above
Original Model perplexity: 16.70
INT8 perplexity:    18.70
GPTQ perplexity:  21.27
```

As you can see from above, the perplexity of the quantized models is higher compared to the normal model, denoting the degradation in quality. However, the increase is not a lot, indicating that quality is not very poor.

## Conclusion

Quantization is a powerful technique that makes LLMs more efficient by reducing memory usage and speeding up inference while keeping accuracy intact. Throughout this blog and the [previous blog](/blog/fp32-to-int8-quantization/), we saw how different quantization methods — from simple Absmax to more advanced techniques like LLM.int8() and GPTQ — handle challenges like outliers and precision loss. I walked through the intuition behind these methods, highlighting how GPTQ leverages Hessian-based optimization to push weight compression even further while keeping performance degradation minimal. You can find the code using transformers library in [this colab notebook](https://colab.research.google.com/drive/1rLTguLJf9OSq5A0rXK2EDC76zzWkBlL9?usp=sharing).

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/making-llms-lighter-a-deep-dive-into-llm-quantization-with-code-70aff50993dc).*
