---
title: "Dataloader for Sequential and Image Datasets Using PyTorch"
description: "How to write PyTorch Dataset and DataLoader classes for an image dataset and for variable-length text, using a vocabulary and a zero-padding collate_fn."
date: 2021-05-08
tags: ["pytorch", "computer vision"]
draft: false
---
Deep learning and machine learning algorithms are ruling the world these days. PyTorch is one of the most commonly used deep learning frameworks for implementing various deep learning algorithms. On the other hand, the learning-based method essentially requires some annotated training dataset which can be used by the model to extract the relation between input data and labels. In order to feed data to the neural network, we define a data loader. In this blog, we will see how to write a data loader for different datasets in the PyTorch framework.

## Dataloader for an image dataset

We will be working on the dog vs cat image classification problem. We have to classify whether the given image is of cat or dog and the dataset can be downloaded from [here](https://www.kaggle.com/c/dogs-vs-cats). The training dataset contains a total of 25,000 images. As this is a classification problem, the label for dog is “**0**” and the label for cat is “**1**”.

Let’s start by importing all the required libraries.

```python
import os
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torch.nn as nn
```

The dataset class for PyTorch framework is defined as a class, whose basic structure is as follows:

```python
class data(Dataset):
   def __init__(self, param1, param2):
        #the function is initialised here
        
   def __len__(self):
        #the function returns length of data 
   
   def __getitem__(self, index):
        #gives one item at a time
```

- The ultimate aim of this class is to provide one data point at a time using function *\_\_getitem\_\_.* This is done using *index* which is passed to the function internally, using a sampler function defined in the Dataloader (will be discussed in the [coming blog](/blog/pytorch-batch-sampler-sequential-data/)).
- The function *\_\_init\_\_* is called when you initialize the object for the dataset. Here, you can pass multiple arguments that will be useful for writing *\_\_getitem\_\_*.
- The *\_\_len\_\_* function is used to return the total length of the dataset. Based on this, *index* will be generated which will then be provided to *\_\_getitem\_\_*.

The format of the dog vs cat dataset is as follows:

```text
data/
   - dog_1.jpg
   - dog_2.jpg
    ...
    ...
    ...
   - cat_1.jpg
   - cat_2.jpg
    ...
    ...
    ...
```

Now that we understand the components required for writing our data loader, let’s delve deeper into our use case.

```python
class data(Dataset):
   def __init__(self, path, transform):
        self.files = os.listdir(path)
        self.transform = transform
        self.path = path

   def __len__(self):
        return len(self.files)

   def __getitem__(self, index):
       filename = self.files[index]
       input = Image.open(os.path.join(self.path, filename))
       label = 0 if filename.find("dog")>=0 else 1
       img_as_tensor = self.transform(input)
       return img_as_tensor, label

transformations = transforms.Compose(
         [transforms.Resize((224,224)),transforms.ToTensor()]
                 )
path = "./data"
train_dataset = data(path, transformations)
dataloader = DataLoader(train_dataset, batch_size=Train_Batch_Size, shuffle=True)
```

- Let us first understand the function *\_\_init\_\_*. The class *data* is initialized with two arguments, *path* and *transform* which are passed as arguments to *\_\_init\_\_*. When we declare an object of this class it internally calls *\_\_init\_\_* which stores the list of names of files in *self.files*, the transform in *self.transform* and the path in *self.path*.
- Since the *\_\_len\_\_* is used to return the length of the whole dataset, I have used *len(self.files)* to return the same.
- The function *\_\_getitem\_\_* is the most crucial, it loads the image, then resizes it, and then converts it into a tensor. An important thing to note here is that the data provided to the neural network should always be normalized. We take care of normalization using *transforms.ToTensor()*. Finally, *\_\_getitem\_\_* returns two things, *img\_as\_tensor* and *label* for the corresponding data point.

After initializing the class *data*, we use a DataLoader function which automatically batches the whole data into a defined batch size. So if your original datapoint size is (3, 224, 224) (that you get from *\_\_getitem\_\_*), each item of the dataloader will have size (*batch\_size*, 3, 224, 224) i.e. it automatically samples *batch\_size* number of datapoints. This is possible in our case because the size of images is constant so the DataLoader function is able to create batches automatically. However, in cases like natural language processing when the size is not constant, we need to write our own batching function.

## Dataloader for a sequential dataset

Let’s deal with sequential datasets i.e. sentences, time series, audio, etc. now. Here *\_\_getitem\_\_* will no longer give us data points with the same size. For example, consider the task of sentiment classification (explained [here](https://medium.com/@AnveeNaik/are-sentiments-at-a-hospital-interpreted-differently-than-at-a-tech-store-37c6f909415f)), then one sentence can be “The flight service was very good” and another could be “I did not get my baggage on the belt, pathetic service.” Here the length of both sentences is different.

To tackle this, let’s answer three questions first.

1. What is batching? — Batching means to merge tensors of multiple data points into a single tensor.
2. Why do we need batching? — Batching is used to make computation faster, because of batching we can process multiple data points together instead of just one at a time.
3. How is batching done? — Since we are merging multiple tensors here, the size along each dimension of the tensor needs to be the same. Since our data points are of varied sizes we have a problem on our hands.

Mainly we need to now tackle the problem of batching.

For the purpose of our discussion here, we will use the IMDB dataset which is a review dataset and can be downloaded from [here](http://ai.stanford.edu/~amaas/data/sentiment/). Since we are dealing with sentences here, the way to process the dataset will vary a bit. Since the neural networks only understand numbers, not words, we will have to convert each word into a number. In order to do that we have to build a vocabulary as explained in the following code.

```python
import os
import gensim
from collections import Counter
import json

train_path = "./aclImdb/train"
test_path = "./aclImdb/test"

#simple function which read the data from directory and return data and label
# you can make your own reader for other dataset.
def reader(path):
	pos_path = os.path.join(path, "pos")
	neg_path = os.path.join(path, "neg")
	data = []
	label = []
	for file in os.listdir(pos_path):
		f = open(os.path.join(pos_path, file))
		data.append(f.read())
		label.append(1)
	for file in os.listdir(neg_path):
		f = open(os.path.join(neg_path, file))
		data.append(f.read())
		label.append(0)
	# print(data[:1])
	return data, label

def build_vocab(data, min_word_count = 5):
	counter = Counter()
	for line in data:
		l = gensim.utils.simple_preprocess(line)
		counter.update(l)
	#initialise a dictionary or look up table
	word2id = {}
	word2id['<pad>'] = 0
	word2id['<unk>'] = 1
	# include only those in dictionary which have occered more than min word count in the entire data.
	words = [word for word, count in counter.items() if count>min_word_count]

	for i, word in enumerate(words):
		word2id[word] = i+2
	
	with open("word2id.json", 'w') as f:
		json.dump(word2id, f)
	return word2id

data, label = reader(train_path)
word2id = build_vocab(data)
print("Dictionary Formed and saved. The length of dictionary is-: ", len(word2id))
```

- The function *reader* is used to read the whole data and it returns a list of all sentences and labels “**0**” for negative review and “**1**” for positive review.
- The function *build\_vocab* takes data and minimum word count as input and gives as output a mapping (named “*word2id*”) of each word to a unique number. For every unknown word going forward the corresponding number will be 1.

Moving on to writing a dataset class for the sequential dataset. Our objective here is to output one item at a time, given an index.

```python
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import gensim

class Dataset_seq(Dataset):
	def __init__(self, word2id, train_path):
		self.word2id = word2id
		self.train_path = train_path
		# read the data and label 
		self.data, self.label = reader(train_path)

	def __getitem__(self, index):
		# return the seq and label 
		seq = self.preprocess(self.data[index])
		label = self.label[index]
		return seq, label

	def __len__(self):
		return(len(self.data))

	def preprocess(self, text):
		# used to convert line into tokens and then into their corresponding numericals values using word2id
		line = gensim.utils.simple_preprocess(text)
		seq = []
		for word in line:
			if word in self.word2id:
				seq.append(self.word2id[word])
			else:
				seq.append(self.word2id['<unk>'])
		#convert list into tensor
		seq = torch.from_numpy(np.array(seq))
		return seq
```

As the functionality of different functions is already discussed above, I will briefly recap.

- The function *\_\_init\_\_* takes *word2id* mapping and *train\_path*. Then *\_\_init\_\_* calls *reader* to get data and labels corresponding to the sentences.
- The function *\_\_len\_\_* returns the length of the whole dataset i.e. self.data.
- The function *preprocess* converts the input sentence into a tensor of numbers, where each number corresponds to the word in the sentence.
- The function *\_\_getitem\_\_* is used to output one processed data point at a time with the help of the *index*.

Coming on to the solution of our problem of each datapoint having different size. The following code defines *collate\_fn*. This function is used to take care of batching data points of different sizes.

```python
train_dataset = Dataset_seq(word2id, train_path)
train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True,collate_fn=collate_fn)
```

```python
def collate_fn(data):
	'''  
	We should build a custom collate_fn rather than using default collate_fn,
	as the size of every sentence is different and merging sequences (including padding) 
	is not supported in default. 
	Args:
		data: list of tuple (training sequence, label)
	Return:
		padded_seq - Padded Sequence, tensor of shape (batch_size, padded_length)
		length - Original length of each sequence(without padding), tensor of shape(batch_size)
		label - tensor of shape (batch_size)
    '''

    #sorting is important for usage pack padded sequence (used in model). It should be in decreasing order.
	data.sort(key=lambda x: len(x[0]), reverse=True)
	sequences, label = zip(*data)
	length = [len(seq) for seq in sequences]
	padded_seq = torch.zeros(len(sequences), max(length)).long()
	for i, seq in enumerate(sequences):
		end = length[i]
		padded_seq[i,:end] = seq
	return padded_seq, torch.from_numpy(np.array(length)), torch.from_numpy(np.array(label))
```

A point to note here is that in a list of tuples, each tuple can have different sizes but in a tensor, the size along all the dimensions needs to be the same in order to merge them.

The *collate\_fn* is automatically given one input named *data,* which is a list of tuples with length equal to batch size. Each tuple contains tensors of numbers (*seq* returned from *\_\_getitem\_\_*) and their corresponding label. For the sake of simplicity, we will call them *sequence* and *label* respectively. So ultimately we have to convert each *sequence* in such a manner that their size becomes constant. To achieve that we perform zero-padding as shown in the code above. Since zero padding is uniformly used for the whole dataset, the model learns that it is not of much use and that it just represents waste values.

We have reached a solution for sure but the question remains, is it an optimal solution? In cases when the original sizes of all the *sequence* vary with a huge difference or in other words with a huge variance, we will end up wasting a lot of GPU memory with zero padding, which is ultimately of no use. There has to be a better way that minimizes the requirement of zero padding! This problem and its solution are discussed [here](/blog/pytorch-batch-sampler-sequential-data/).

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/dataloader-for-sequential-data-using-pytorch-deep-learning-framework-part-2-ed3ad5f6ad82).*
