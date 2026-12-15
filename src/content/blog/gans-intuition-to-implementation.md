---
title: "Generative Adversarial Networks (GANs) — From Intuition to Implementation"
description: "An intuitive walkthrough of how a GAN generator and discriminator are trained against each other, with PyTorch code for each step."
date: 2021-05-05
tags: ["generative models", "pytorch", "computer vision"]
draft: false
---
Formally GANs are defined as **two neural networks contesting with each other in a game (in the sense of game theory, often but not always in the form of a zero-sum game). Given a training set, this technique learns to generate new data with the same statistics as the training set.** This definition seems very mathematical, which might not be very useful if you are more interested in implementing the algorithm. In this blog, I am going to provide you with intuition on how the algorithm works and how you can implement the same.

GANs are something that generates new data of better quality as compared to a normal neural network. We can describe it as **two networks competing with each other and this competition leads to better results because both are trying to beat each other.**

Its applications are intriguing and it enables us to solve many real-world problems. Let us look at some of its applications first:

- Generating faces which bear a striking similarity to actual human faces.
- Image to Image translation — Given an image of edges the network can generate a colored picture of the object, or given a picture in night condition it can convert it into day condition which has its immense use in autonomous driving.

<figure>
  <img src="/images/blog/gans-intuition-to-implementation/01.png" alt="Image-to-image translation examples: a handbag sketch turned into a photo, a night street scene turned into day, and zebras turned into horses and a horse into a zebra" width="637" height="406" loading="lazy" />
  <figcaption>Image by <a href="https://arxiv.org/pdf/1611.07004.pdf">Paper</a></figcaption>
</figure>

- Inpainting — Given a distorted image it can generate the complete image which has a great application in video post-processing, damaged video recovery, and video editing.

<figure>
  <img src="/images/blog/gans-intuition-to-implementation/02.png" alt="Video object removal examples: a person walking beside a tiger and a panda are removed from the frames and the background is filled in" width="521" height="293" loading="lazy" />
  <figcaption>Object Removal, Image by <a href="https://github.com/amjltc295/Free-Form-Video-Inpainting">Paper</a></figcaption>
</figure>

<figure>
  <img src="/images/blog/gans-intuition-to-implementation/03.gif" alt="Animated video inpainting demo: a face covered by free-form black strokes on the left and the restored face on the right" width="256" height="128" loading="lazy" />
  <figcaption>GIF by <a href="https://github.com/amjltc295/Free-Form-Video-Inpainting">LGTSM</a></figcaption>
</figure>

Now let’s delve deeper to know about GANs. By formal definition, we know that in this algorithm there are two networks. One of them is termed as **Generator** and the other as a **Discriminator**.

The Generator network generates data with some statistical property. We want that statistical property to be the same as the kind of output which we aim to get. For example, in the image-to-image translation from night to day, it should be able to generate day images properly. While in generating new faces it should be able to give an output that is similar to real-world faces etc.

*The code below is the architecture of the generator. It is taking a random input of fixed size (random_size) and then generating a flattened image (1D array of size height\*width), to visualize the image from the output we will have to reshape the output vector to appropriate (height, width). Here I have used fully connected layers for generator architecture.*

```python
class Generator(nn.Module):
    def __init__(self, random_size, hidden_size, image_size):
        super(Generator, self).__init__()
        #random _size -> 64, 
        #Input is random noise with a fixed size
        self.fc1 = nn.Linear(random_size, hidden_size) 
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        #Final output is of shape equal to image size, 
        #For MNIST -> 784 (as flatten)
        self.fc3 = nn.Linear(hidden_size, image_size) 
                                                      
        self.tanh = nn.Tanh()
    def forward(self, x):
        out_fc1 = self.fc1(x)
        out_relu = self.relu(out_fc1)
        out_fc2 = self.fc2(out_relu)
        out_relu2 = self.relu(out_fc2)
        out_fc3 = self.fc3(out_relu2)
        out = self.tanh(out_fc3)
        return(out)
```

*Generator architecture*

The Discriminator acts as a **critique** for the generator (explained later). Its main work is, given a feature point/Image it tries to classify the feature point/Image in the required categories. For instance, given an image, the discriminator will try to classify the given image as real or fake (here the output from the generator can be fake). In the case of domain adaptation, it tries to classify the given feature as a source or target domain feature.

*The code below is the architecture of the discriminator. It is taking a flattened image (shape -> height\*width) as the input and then classifying the input as real or fake. Here I have used fully connected layers.*

```python
class Discriminator(nn.Module):
    def __init__(self, image_size, hidden_size):
        super(Discriminator, self).__init__()
        # Instead of linear layer one can also use 2d convolution.
        #Imapge_size -> 784 for MNIST, hidden size is hyperparameter
        self.fc1 = nn.Linear(image_size, hidden_size) 
        self.relu = nn.LeakyReLU(0.2) #this is the negative slope. 
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        #the final output is of shape 1, to classify real or fake
        self.fc3 = nn.Linear(hidden_size, 1) 
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        out_fc1 = self.fc1(x)
        out_relu = self.relu(out_fc1)
        out_fc2 = self.fc2(out_relu)
        out_relu2 = self.relu(out_fc2)
        out_fc3 = self.fc3(out_relu2)
        out = self.sigmoid(out_fc3)
        return (out)
```

*Discriminator Architecture*

As we have now seen the roles of individual models, let us see how they help each other.

## Training Only Generator

Let us assume that we have a discriminator which is trained i.e. it can correctly classify images as real and fake (which is not the case in general) and we are only training our generator. Then we use this critique as feedback to generate close to real images using a generator. Consider the training process of the generator as follows:

- **Initially**, it will produce some random output (denoted by **G(z)**) because of the random initialization of weights of the neural network. When this is passed through the discriminator, it would certainly be classified as fake by the discriminator.

<figure>
  <img src="/images/blog/gans-intuition-to-implementation/04.png" alt="Diagram: at the start of training the generator outputs a noisy image, which the discriminator classifies as Fake" width="541" height="92" loading="lazy" />
  <figcaption>When we start training (Image by Author)</figcaption>
</figure>

- **Finally**, when we have trained the generator model, we want the output to be very similar to the training dataset i.e. our discriminator should classify the generator’s output (G(z)) as real.

<figure>
  <img src="/images/blog/gans-intuition-to-implementation/05.png" alt="Diagram: at the end of training the generator outputs a realistic handwritten digit, which the discriminator classifies as Real" width="541" height="93" loading="lazy" />
  <figcaption>At the end of training (Image by Author)</figcaption>
</figure>

In order to train the generator, we compute the loss using the output from the discriminator, by taking the label for **G(z)** as real data i.e. we enforce the generator to produce output which the discriminator can classify as real. This way the discriminator helps the generator. For better clarification have a look at the loss formula below:

$$
\nabla_{\theta_g} \frac{1}{m} \sum_{i=1}^{m} \log\left(1 - D\left(G\left(z^{(i)}\right)\right)\right)
$$

*Loss for generator*

**Ideally,** for a real image, the output of the discriminator is 0 and for the fake image its output is 1. To minimize the above loss, the output **D(G(z))** should be close to 0 i.e. we are training generator so that its output is classified as real by the discriminator.

*The below code shows the training scheme of the generator. The output of generator G(z) is fed to the discriminator and then the loss is computed by taking labels for input to discriminator as a real image. Then the loss is used to update the parameters of the generator.*

```python
#to train the generator
# Input to generator is a noise of size random_size
z = torch.randn(batch_size, random_size) 
output_image = generator(z)
output_discriminator = discriminator(output_image)

#to train the generator the output of this should be compared with real_labels. 
#so we compare the output by real label. 
#criterion -> BCE Loss
g_loss = criterion(outputs, real_labels)

optimizer_g.zero_grad()
g_loss.backward()
optimizer_g.step()
```

*Training Generator*

## Training Only Discriminator

Now let us assume that we have a generator that produces fake images i.e. the quality of output is bad and we are only training our discriminator. Training discriminator is the same as training a normal classifier. When our input is fake images it classifies as fake and when input is real (i.e. from training data) it classifies as real.

<figure>
  <img src="/images/blog/gans-intuition-to-implementation/07.png" alt="Discriminator training: noisy images from the generator and real MNIST digits from the training data are both fed to the discriminator, which predicts real or fake" width="707" height="411" loading="lazy" />
  <figcaption>Training Discriminator (Image by Author)</figcaption>
</figure>

$$
\nabla_{\theta_d} \frac{1}{m} \sum_{i=1}^{m} \left[\log D\left(x^{(i)}\right) + \log\left(1 - D\left(G\left(z^{(i)}\right)\right)\right)\right]
$$

*Loss of Discriminator (formula from the [paper](https://arxiv.org/pdf/1406.2661.pdf))*

The above loss formula enforces the discriminator to classify real output as 1 and fake/generated output as 0.

*Below is the training scheme of the discriminator, we first feed real images (from the training data) to the discriminator and compute the loss by taking labels of these images as real. Then we feed fake images (output of the generator, G(z)) to the discriminator and compute the loss by taking labels of G(z) as fake.*

```python
#To train the Discriminator
output_d_real = discriminator(real_images)
d_real_loss = criterion(output_d_real, real_labels)

z = torch.randn(batch_size, random_size).to(device)
fake_images = generator(z)
output_d_fake = discriminator(fake_images)
d_fake_loss = criterion(output_d_fake, fake_labels)
d_loss = d_real_loss + d_fake_loss

optimizer_d.zero_grad()
d_loss.backward()
optimizer_d.step()#this is going to update only parameters of discriminator
```

*Training Discriminator*

Now we have discussed how we can individually train both generator and discriminator. However, in real-world scenarios, we have to train both of them simultaneously.

## The Full Training

Consider, both of the networks have random weights initially. First, we train the discriminator by classifying the output of the generator as fake & training data as real, and update only the parameters of the discriminator. Then we train the generator, where using discriminator we try to classify the output of generator (**G(z)**) as real and update only the parameters of the generator. Now if our training is stable and all goes as expected then we can stop training when the output of the discriminator is the same for the training data and the output from the generator i.e. the discriminator cannot differentiate between the two.

```python
#To train the Discriminator
output_d_real = discriminator(real_images)
d_real_loss = criterion(output_d_real, real_labels)

z = torch.randn(batch_size, random_size).to(device)
fake_images = generator(z)
output_d_fake = discriminator(fake_images)
d_fake_loss = criterion(output_d_fake, fake_labels)
d_loss = d_real_loss + d_fake_loss

optimizer_d.zero_grad()
d_loss.backward()
optimizer_d.step()#this is going to update only parameters of discriminator

#to train the generator
# Input to generator is a noise of size random_size
z = torch.randn(batch_size, random_size) 
output_image = generator(z)
output_discriminator = discriminator(output_image)

#to train the generator the output of this should be compared with real_labels. 
#so we compare the output by real label. 

g_loss = criterion(outputs, real_labels)

optimizer_g.zero_grad()
g_loss.backward()
optimizer_g.step()
```

*Training GAN*

With this, we finish the introduction to GANs. I hope this blog provides you with a good intuition on working of GANs. The complete implementation can be found at the following GitHub repository.

[GANS.ipynb in the harsh-99/PyTorch-Tutorials repository](https://github.com/harsh-99/PyTorch-Tutorials/blob/master/GANS.ipynb)

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/generative-adversarial-networks-gans-from-intuition-to-implementation-436dc5bd237f).*
