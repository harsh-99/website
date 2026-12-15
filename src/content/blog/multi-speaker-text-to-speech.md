---
title: "Text to Speech System for Multi-Speaker Setting"
description: "Two ways to make a TTS model speak in a chosen voice: fine-tune a single-speaker model, or add a speaker encoder trained on multi-speaker data."
date: 2021-05-18
tags: ["speech", "text-to-speech", "fine-tuning"]
draft: false
---
What would you want to do if you could generate the voice of your favorite celebrity?

I would definitely make Beyonce sing a song written by me, but for her sake and mine, it will just be for my ears…

Before I get ahead of myself, let me clearly define the objective of this blog. Given text and some voice clips of the desired speaker (say, Beyonce), I want my AI to output an audio clip where Beyonce is speaking the text that I input to this code. So essentially, this is the same Text To Speech (TTS) problem we saw [earlier](/blog/text-to-speech-explained/) but with an added constraint to output the speech in a particular speaker’s voice.

In this blog, I share two methods that can complete our task, and I will be comparing these two methods at the end.

To brush up on some of the basic terms used throughout this blog:

Voice: I have used this term to refer to the identity of a speaker.

Speech: Speech can interchangeably be called audio. When we refer to these terms, we are not talking specifically about one speaker.

Dataset for TTS system: It consists of text and the corresponding speech.

Single Speaker Dataset: It contains all the audio clips in the voice of just a single speaker. Text to speech mapping in the dataset corresponds to a single speaker.

Multi Speaker Dataset: It contains audio clips in the voice of multiple speakers. Text to speech mapping in the dataset corresponds to multiple speakers. It may or may not happen that for each piece of text, there is an audio clip for every speaker.

> To understand more basic terminology about speech processing using deep learning, please refer to [this](/blog/speech-processing-terms/) blog.

## Method 1

Suppose I have trained a TTS system on a single speaker dataset (as in the above-linked [blog](/blog/text-to-speech-explained/)). Let’s say that dataset is in my voice. In this case, during inference, the TTS system will generate the corresponding speech in my voice for any input text. Now I have some voice clips available of the desired speaker (Beyonce), and I have manually annotated the text of each clip (more like a song). To generate her voice, all I need to do is fine-tune (re-train) the available TTS system with the new small Beyonce dataset. How will this complete our task?

- Fine-tuning will make our previous model overfit to produce the speech in Beyonce’s voice.
- Training a TTS model essentially involves two tasks: 1) Learning how to convert the text to the content of audio, 2) Learning the style of the audio we need to generate i.e. the voice in which speech will be generated. When we are re-training the model we will just focus on the second part, the model will just try to learn a new style, whereas there would not be many changes in the first part.

How many voice clips will we need to fine-tune the model to Beyonce’s voice? — The more clips, the better. But it would be more useful for sure to have a model that could easily adapt to new datasets, like in this [paper](https://arxiv.org/pdf/2103.00993v1.pdf).

## Method 2

Now let’s talk about what to do if we have a multi-speaker dataset (where one of the speakers is Beyonce). In this case, along with the text and speech, we will require some information about the speakers as well. This information will enable the model to generate the audio for a fixed length of text in a specific speaker’s voice.

<figure>
  <img src="/images/blog/multi-speaker-text-to-speech/01.png" alt="Multi-speaker TTS block diagram: a speaker encoder turns a voice clip into an embedding that joins the encoder's latent feature before the decoder, followed by the vocoder" width="1247" height="551" loading="lazy" />
  <figcaption>TTS system (Image by Author)</figcaption>
</figure>

To understand the importance and working of the preprocessor, encoder, decoder, and vocoder, refer [here](/blog/text-to-speech-explained/). The important addition here is the speaker encoder, which takes as input a voice clip of the speaker and generates an embedding (called speaker embedding) representing the speaker's identity. The speaker embedding and the embedding from the encoder are merged and passed on to the decoder, whose output is further passed to the vocoder.

We expect that the audio output from the vocoder has a voice similar to the speaker whose voice clip we passed as input to the speaker encoder. So at the time of inference, we will pass Beyonce’s voice clip (desired speaker’s voice clip) to the speaker encoder, and we will get the resulting audio in her (their) voice.

Phew, that seemed straightforward!

An added note here would be that we definitely want the speaker encoder to generate speaker embedding such that the embeddings of two speakers are far away so that the model does not confuse the two voices. I won’t go into details on how we can achieve that since here, we are more focused on generating speech in different voices, not the training of the speaker encoder.

Do [check this](https://google.github.io/tacotron/publications/speaker_adaptation/) to listen to some of the audio samples generated using this method.

## Comparison between the two methods

- Method 1 is few-shot adaptive, i.e., it will require more than one voice clip of the desired speaker, and we will have to re-train the model. In contrast, method 2 is zero-shot adaptive, i.e., it will require only one voice clip of the desired speaker, and we do not require any extra training.
- Method 1 does not have any changes in the model architecture compared to the standard TTS system, whereas in method 2, the speaker encoder is introduced in the model.
- Method 1 is only applicable when we have a single speaker dataset during training, whereas method 2 is applicable only for a multi-speaker dataset.

I hope this blog helped you learn how to generate the voice of multiple people using a Text to Speech system.

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/text-to-speech-system-for-multi-speaker-setting-35e83f84e669).*
