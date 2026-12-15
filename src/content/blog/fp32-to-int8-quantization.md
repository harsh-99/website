---
title: "From FP32 to INT8: The Science of Shrinking AI Models"
description: "How FP32, FP16, BF16 and INT8 store numbers, and how absmax and zero-point quantization shrink a PyTorch MNIST model, with code."
date: 2025-02-12
tags: ["quantization", "efficient ml", "pytorch"]
draft: false
---
The training compute requirement for the famous AI models has become 45x in the last 10 years! The graph below contains data of this training compute requirement of notable AI models, over the years. Fitting a line on this data shows us that the requirement has increased 4.5 times per year.

<figure>
  <img src="/images/blog/fp32-to-int8-quantization/00.png" alt="Epoch AI scatter plot of training compute in FLOP (log scale) for 447 notable AI models by publication date, 2009 to 2025, with a dashed 4.5x per year trend line" width="1600" height="1150" loading="lazy" />
  <figcaption>Image from <a href="https://epoch.ai/data/notable-ai-models">https://epoch.ai/data/notable-ai-models</a> with CC license</figcaption>
</figure>

In the context of AI models, training compute refers to the total computational power needed to train a model, which is proportional to the memory required. This includes both the storage for the model’s trainable parameters and the memory needed for the intermediate values generated during inference, which result from the input interacting with the parameters. As models grow larger, both the computational and memory requirements increase drastically.

For a computer, **memory** is ultimately measured in bits. One way to optimize memory usage is by changing how numbers are represented within the model. This technique, known as **quantization**, reduces the precision of numbers to save space and improve efficiency. Before diving into quantization, let’s first explore the different ways numbers can be represented in a computer.

## Numerical Representation in a Computer

The parameter values in a model are very commonly represented as floating point numbers. Typically, a floating point number uses *n* bits to store a numerical value. These *n* bits are partitioned into three distinct components:

**Sign** — The sign bit uses one bit to indicate if the number is positive or negative. If its value is 0 then it’s a positive number else it’s a negative number.

**Exponent** — A set of bits that represent the power of 2. To accommodate both positive and negative exponents, a biased representation is used. The value of bias depends on the data type (detailed below in the blog).

**Mantissa** — The bits that represent the fractional part of a floating-point number, normalized so that the first digit is always 1 (which is implied and not stored).

The number could be calculated using the following formula.

$$
(-1)^{sign} * (2)^{exponent-bias} * (mantissa)
$$

Now, let me define some of the commonly used data types to represent the numbers.

**FP32 -:** It uses 32 bits/4 bytes to represent the number. The first bit represents the sign, the next 8 bits represent the exponent and the remaining 23 bits represent the mantissa. The bias in this case will be $2^{(8-1)} - 1 = 127$.

**FP16 -:** It uses 16 bits/2 bytes to represent a floating point number. The first bit represents the sign, the next 5 bits represent the exponent and the remaining 10 bits represent mantissa. The bias in this case will be $2^{(5-1)} - 1 = 15$.

<figure>
  <img src="/images/blog/fp32-to-int8-quantization/02.png" alt="FP16 bit layout of the example number: sign bit 1, 5-bit biased exponent 11000 (bit weights 2^4 to 2^0) and 10-bit mantissa 1100000000 (bit weights 2^-1 to 2^-10)" width="1460" height="254" loading="lazy" />
  <figcaption>Image by Author</figcaption>
</figure>

Example calculation:

Sign = $(-1)^{1} = -1$

Exponent = $2^{4} + 2^{3} = 24$, Bias = 15

Biased exponent = exponent-bias = 9

Fraction = $2^{-1} + 2^{-2} = 0.5 + 0.25 = 0.75$

The floating point number = $-1 \times 2^{9} \times (1.75) = -896.0$

**BF16 -:** It also uses 16 bits/2 bytes to represent the number. The first bit represents sign, the next 8 bits represent exponent and the remaining 7 bits represent mantissa. The bias in this case will be $2^{(8-1)} - 1 = 127$.

<figure>
  <img src="/images/blog/fp32-to-int8-quantization/03.png" alt="BF16 bit layout: sign bit 1, 8-bit biased exponent 01011000 (bit weights 2^7 to 2^0) and 7-bit mantissa 1100000 (bit weights 2^-1 to 2^-7)" width="1376" height="274" loading="lazy" />
  <figcaption>Image by Author</figcaption>
</figure>

The main difference here between FP16 and BF16 is of the range of numbers that can be represented. BF16 could represent much larger numbers compared to FP16, making it suitable for capturing outliers (since they are usually quite large in magnitude) present in models. This makes BF16 a more preferable representation for model parameters.

**INT8 -:** It uses 8 bits/1 byte to represent the number. The first bit is the sign bit. Remaining 7 bits represent the magnitude.

<figure>
  <img src="/images/blog/fp32-to-int8-quantization/04.png" alt="INT8 bit layout: sign bit 1 followed by seven magnitude bits 1011000 (bit weights 2^6 to 2^0)" width="682" height="262" loading="lazy" />
  <figcaption>Image by Author</figcaption>
</figure>

Now that we have some basic understanding about numerical representation, you can see that we can reduce the memory requirements 4 times just by converting parameters from FP32 to INT8. Now we do not need to map the entire range of FP32 to INT8, we just need to map the range of our model parameters into INT8. In quantization, we will explore some of the methods to do this conversion. In this blog, we will be focusing only on **Post-training quantization** i.e. once the model is trained how do we convert the parameters to represent them with fewer bits. There is another branch of quantization called Quantization Aware Training, where the training of the model is done in a quantized manner. This I leave to explore in later blogs.

Below is the code of training a normal neural network on the MNIST dataset. In different quantization techniques we will implement the quantization on neural network and see how performance of the model changes with different techniques.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# -------------------------------
# 1. Setup: Data, Model, Training
# -------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(root="./data", train=True,
                                           transform=transform, download=True)
test_dataset = torchvision.datasets.MNIST(root="./data", train=False,
                                          transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Define our neural network model
class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.fc1 = nn.Linear(28*28, 128, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10, bias=False)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # flatten
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = NeuralNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train for a few epochs
epochs = 5
model.train()
for epoch in range(epochs):
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")

# Evaluate the float model (for reference)
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f"Float model Test Accuracy: {100 * correct / total:.2f}%")
```

```text
# The output is as follows
Epoch 1/5, Loss: 0.3849
Epoch 2/5, Loss: 0.1989
Epoch 3/5, Loss: 0.1426
Epoch 4/5, Loss: 0.1179
Epoch 5/5, Loss: 0.1007
Float model Test Accuracy: 96.43%
```

## Absmax Quantization

Absmax quantization is a form of **symmetric quantization** in which we divide the original weight with the maximum value present in tensor and multiply it with 127 to convert the model weights into INT8 format. The reason it is called symmetric quantization is because the original weights are mapped to a symmetric range around zero in the quantized space.

$$
X_{quant} = \left(\frac{X}{max(|X|)} * 127\right)
$$

$$
X_{dequant} = \left(\frac{X_{quant}}{127} * max(|X|)\right)
$$

This is implemented as a function below.

```python
def quantize_absmax_with_scale(tensor):
    max_val = tensor.abs().max()
    # Avoid division by zero
    if max_val == 0:
        scaling_factor = 1.0
    else:
        scaling_factor = 127.0 / max_val
    q_tensor = torch.round(tensor * scaling_factor).to(torch.int8)
    deq_tensor = q_tensor.float() / scaling_factor
    return q_tensor, deq_tensor, scaling_factor
```

Using this to quantize the above model and storing the scale as well.

```python
def quantize_model_with_scale(model):
    """
    For each parameter in the model, quantize using quantize_absmax_with_scale
    and store a tuple (quantized_weight, scaling_factor) in a dictionary.
    """
    quantized_params = {}
    for name, param in model.named_parameters():
        q_param, _, s = quantize_absmax_with_scale(param.data)
        quantized_params[name] = (q_param, s)
    return quantized_params

# Quantize model weights and save the dictionary.
quantized_model_params = quantize_model_with_scale(model)

# For illustration, print shapes and dtypes of quantized weights:
for name, (q_param, scale) in quantized_model_params.items():
    print(f"{name}: shape = {q_param.shape}, dtype = {q_param.dtype}, scale = {scale:.4f}")
```

```text
# The output is as follows
fc1.weight: shape = torch.Size([128, 784]), dtype = torch.int8, scale = 220.2329
fc2.weight: shape = torch.Size([10, 128]), dtype = torch.int8, scale = 187.5100
```

For absmax, I will show the changes which happen in the model forward pass to give you a detailed understanding of how things work under the hood. In the forward pass of the model we quantize our **input** as well as **intermediate activation** and obviously **model parameters**. This will ensure low memory consumption and faster inference speed.

```python
def quantized_forward(x, quantized_params):
    # ---- Layer 1: Quantize input, then do FC1 ----
    # Flatten the input (assumes MNIST images)
    x = x.view(x.size(0), -1)
    
    # Quantize input activation
    q_x, deq_x, s_x = quantize_absmax_with_scale(x)
    
    # Get quantized weights and scaling factor for fc1.
    # (We stored them using the name "fc1.weight")
    q_w1, s_w1 = quantized_params['fc1.weight']
    # Note: q_x is int8, q_w1 is int8. We perform matrix multiply in int32 to avoid overflow
    y_int = torch.matmul(q_x.int(), q_w1.t().int())
    # Re-scale the result to dequantize: the float approximation is given by
    y = y_int.float() / (s_x * s_w1)

    #compute relu in floating value 
    y_relu = torch.relu(y)
    #quantize the activation again
    q_y_relu, deq_y_relu, s_y_relu = quantize_absmax_with_scale(y_relu)
    
    # ---- Layer 2: FC2 ----
    q_w2, s_w2 = quantized_params['fc2.weight']
    # Multiply: note that we use the quantized activation (q_y_relu) from fc1.
    z_int = torch.matmul(q_y_relu.int(), q_w2.t().int())
    # Re-scale the result:
    z = z_int.float() / (s_y_relu * s_w2)
    
    # The output z (float) is our final prediction logits.
    # we could also have given z_int as output for evaluating model
    return z


correct_q = 0
total_q = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        # Use our custom quantized forward pass
        outputs = quantized_forward(images, quantized_model_params)
        _, predicted = torch.max(outputs, 1)
        total_q += labels.size(0)
        correct_q += (predicted == labels).sum().item()

print(f"Quantized model Test Accuracy: {100 * correct_q / total_q:.2f}%")
```

```text
# The output is as follows
Quantized model Test Accuracy: 96.35%
```

## Zero Point Quantization

Zero-point quantization is a form of **asymmetric quantization**. Here, model weights are first scaled based on the total range of values (e.g., 255 for 8-bit quantization) and then divided by the difference between the maximum and minimum model parameters. This scaled distribution is then shifted by a **zero-point** to map it into the range **[-128, 127]** (note the additional value compared to absolute max quantization).

The process begins with calculating the **scale factor** and the **zero-point value**:

$$
scale = \frac{255}{max(X) - min(X)}
$$

$$
zero = -round(min(X) * scale) - 128
$$

$$
X_{quant} = round(scale * X + zero)
$$

$$
X_{dequant} = \frac{X_{quant} - zero}{scale}
$$

This can be implemented as follows:

```python
def quantize_with_zeropoint(X):
    # Compute the range of values
    value_range = torch.max(X) - torch.min(X)
    value_range = value_range if value_range != 0 else 1  # Avoid division by zero
    # Determine the scale factor
    scale_factor = 255 / value_range
    # Compute zero-point adjustment
    zero_point = (-scale_factor * torch.min(X) - 128).round()
    # Apply quantization
    X_quantized = torch.clip((X * scale_factor + zero_point).round(), -128, 127)
    # Perform dequantization
    X_dequantized = (X_quantized - zero_point) / scale_factor

    return X_quantized.to(torch.int8), X_dequantized
```

For zero-point implementation, I will use the torch quantization library. This will 1) tell you how to use torch quantization 2) what options torch quantization provides 3) when to use which option.

There are two methods to do asymmetric (zero-point) quantization using torch quantization 1) **Dynamic Quantization** and 2) **Static Quantization**. In both cases, model weights are quantized before-hand i.e. before the forward pass of the model. The key difference between the two is quantization of input and intermediate activation. In Dynamic quantization, calculation of scale factor and zero point for input and activation happens during the runtime and hence the quantization also happens during the runtime. This type of quantization is useful in cases where the model execution time is more dependent on loading weights from memory rather than computing matrix multiplication as is the case in transformer models and LSTM layers.

**Dynamic Quantization**

```python
from torch.quantization import quantize_dynamic

# Apply dynamic quantization
quantized_model = quantize_dynamic(
    model,  # Model to quantize
    {nn.Linear},  # Layers to quantize (Only Linear layers)
    dtype=torch.qint8  # Use int8 weights
).to(device)

# Print model structure after quantization
print("\nQuantized Model Structure:\n", quantized_model)

quantized_model.eval()
correct_q = 0
total_q = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = quantized_model(images)  # Uses quantized model
        _, predicted = torch.max(outputs, 1)
        total_q += labels.size(0)
        correct_q += (predicted == labels).sum().item()

print(f"Quantized Model Test Accuracy: {100 * correct_q / total_q:.2f}%")
```

```text
# The output is as follows
Quantized Model Structure:
 NeuralNet(
  (fc1): DynamicQuantizedLinear(in_features=784, out_features=128, dtype=torch.qint8, qscheme=torch.per_tensor_affine)
  (relu): ReLU()
  (fc2): DynamicQuantizedLinear(in_features=128, out_features=10, dtype=torch.qint8, qscheme=torch.per_tensor_affine)
)
Quantized Model Test Accuracy: 96.43%
```

**Static Quantization**

In Static quantization, calculation of scale factor and zero point for input and activation happens beforehand by passing some sample data through the model and calculating all the variables required. This type of quantization is useful with CNN layers. For implementing this, we will first make some changes in the model.

```python
class QuantizedNeuralNet(NeuralNet):
    def __init__(self):
        super(QuantizedNeuralNet, self).__init__()
        # Add Quantization Stubs
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)  # Quantize input
        x = super().forward(x)  # Pass through the original layers
        x = self.dequant(x)  # Dequantize output
        return x

# Convert the trained model to a quantization-ready model
model_fp32_q = QuantizedNeuralNet()
model_fp32_q.load_state_dict(model.state_dict())  # Load trained weights
model_fp32_q.to(device)
```

```text
#The output is as follows
QuantizedNeuralNet(
  (fc1): Linear(in_features=784, out_features=128, bias=False)
  (relu): ReLU()
  (fc2): Linear(in_features=128, out_features=10, bias=False)
  (quant): QuantStub()
  (dequant): DeQuantStub()
)
```

Then we do a forward pass of the model and calculate the min and max value which we will be storing in model for input quantization.

```python
model_fp32_q.qconfig = torch.quantization.get_default_qconfig('fbgemm')  # Best for CPUs
torch.quantization.prepare(model_fp32_q, inplace=True)

def calibrate(model, data_loader, num_batches=100):
    model.eval()
    with torch.no_grad():
        for i, (images, _) in enumerate(data_loader):
            if i >= num_batches:
                break
            images = images.to(device)
            model(images)

calibrate(model_fp32_q, train_loader)
```

Finally we quantize the model and do evaluation.

```python
model_int8 = torch.quantization.convert(model_fp32_q, inplace=True)

# Print model structure after quantization
print("\nQuantized Model Structure:\n", model_int8)

# ---------------------------------
# 7. Evaluate Quantized Model
# ---------------------------------
model_int8.eval()
correct_q = 0
total_q = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model_int8(images)
        _, predicted = torch.max(outputs, 1)
        total_q += labels.size(0)
        correct_q += (predicted == labels).sum().item()

print(f"Quantized Model Test Accuracy: {100 * correct_q / total_q:.2f}%")
```

```text
#The output is as follows 
Quantized Model Structure:
 QuantizedNeuralNet(
  (fc1): QuantizedLinear(in_features=784, out_features=128, scale=0.4210638105869293, zero_point=60, qscheme=torch.per_channel_affine)
  (relu): ReLU()
  (fc2): QuantizedLinear(in_features=128, out_features=10, scale=0.44779446721076965, zero_point=80, qscheme=torch.per_channel_affine)
  (quant): Quantize(scale=tensor([0.0157]), zero_point=tensor([64]), dtype=torch.quint8)
  (dequant): DeQuantize()
)
Quantized Model Test Accuracy: 96.27%
```

## Visualisation

Let’s visualise how original value and de-quantized value have errors, on sample data.

<figure>
  <img src="/images/blog/fp32-to-int8-quantization/11.png" alt="Scatter plot of 100 sample values comparing original FP32 values with values dequantized from INT8 after zero-point quantization; the points almost exactly overlap" width="1600" height="857" loading="lazy" />
</figure>

<figure>
  <img src="/images/blog/fp32-to-int8-quantization/12.png" alt="Scatter plot of the same 100 sample values for absmax quantization, with original FP32 and dequantized INT8 values almost exactly overlapping" width="1600" height="860" loading="lazy" />
  <figcaption>Image by Author</figcaption>
</figure>

The error is not huge for the sample data we took. One important thing to note is errors accumulate in very large models, which might lead to a drastic drop in performance. I will write a separate blog for quantizing very large models such as LLMs ([here it is](/blog/llm-quantization-llm-int8-gptq/)).

## Conclusion

In this blog, we saw some of the very basic quantization methods and implemented the various methods. For absmax, we rewrote the model forward pass ourselves to get an in-depth understanding of how things work and then we utilized torch quantization for zero-point quantization. The entire code is available in [Google Colab](https://colab.research.google.com/drive/1fJEldWkETU8O9wFqQc6Ap7YPB61WZ2wA?usp=sharing).

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/from-fp32-to-int8-the-science-of-shrinking-ai-models-514741f81eec).*
