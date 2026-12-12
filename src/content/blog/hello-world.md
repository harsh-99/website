---
title: "Hello, world: why I'm starting this blog"
description: "What I plan to write about here, and a quick tour of what a post can hold: code, math, quotes and pictures."
date: 2026-12-12
tags: ["meta", "efficient ml"]
draft: false
---

This is a sample post. It shows everything a post can do, so you can copy it as a starting point and delete what you don't need.

## What I'll write about

Mostly the things I spend my days on:

- **Efficient ML:** quantization, pruning and distillation, and what actually holds up when you try them on real models.
- **Computer vision and VLMs:** how vision-language models see, and how to make them cheaper to run.
- **Retrieval:** dense retrievers, instructions and prefixes, and why small choices matter.
- **Experiment write-ups:** short notes on things I tried, including the ones that didn't work.

> Write the post you wish you had found when you started.

## Code

Code blocks get syntax highlighting that follows the reader's light or dark theme:

```python
import torch

def quantize_int4(w: torch.Tensor):
    """Symmetric per-channel 4-bit quantization."""
    scale = w.abs().amax(dim=1, keepdim=True) / 7
    q = torch.clamp(torch.round(w / scale), -8, 7)
    return q.to(torch.int8), scale
```

## Math

Inline math like $\hat{w} = s \cdot \mathrm{round}(w / s)$ works, and so do display equations:

$$
\mathcal{L}_{\text{KD}} = \tau^2 \, \mathrm{KL}\big(\sigma(z_t / \tau) \,\|\, \sigma(z_s / \tau)\big)
$$

## Tables

| Precision | Bits per weight | Memory for 7B params |
| --- | --- | --- |
| fp16 | 16 | about 14 GB |
| int8 | 8 | about 7 GB |
| int4 | 4 | about 3.5 GB |

## Pictures

Put an image in the `public/images/` folder and link to it like this:

```markdown
![What the picture shows](/images/my-figure.png)
```

That's it. Thanks for reading.
