---
title: "Basic Text to Speech, Explained"
description: "How a deep learning text-to-speech system works: preprocessor, encoder, decoder and vocoder, and why the decoder predicts mel spectrograms, not audio."
date: 2021-05-11
tags: ["speech", "text-to-speech"]
draft: false
---
As the title suggests, in this blog we are going to learn about text to speech (TTS) synthesis. What is the first bell which rings in your mind when you listen to text to speech? For me, it's Alexa, Google Home, Siri, and many other conversational bots that are on an exponential rise currently. Advances in deep learning research have helped us to generate human-like voices, so let’s see how we can use that. I’ll start with a few definitions, but if you want to understand these more then read [this](/blog/speech-processing-terms/) blog first.

**Phoneme:** A phoneme is the smallest unit of sound that makes a word’s pronunciation and meaning different from another word.

**Prosody:** The patterns of rhythm and sound used in poetry.

**Mel-spectrogram:** It is derived by applying a non-linear transformation to the frequency axis of short-time Fourier transform (STFT) of audio, to reduce the dimensionality. It emphasizes details in low frequencies which are very important to distinguish speech and de-emphasizes details in high frequencies which usually are noise.

I strongly recommend that you read this [article](/blog/speech-processing-terms/) before continuing because here I have explained the above terms and other basics of audio in detail. Now, let’s understand the basic structure that deep learning algorithms use for designing a TTS system.

## Text-to-Speech (TTS) Structure

<figure>
  <img src="/images/blog/text-to-speech-explained/01.png" alt="TTS block diagram: text goes through a preprocessor, encoder, decoder and vocoder in sequence, passing a linguistic feature, then a latent feature, then an acoustic feature between the blocks" width="1145" height="257" loading="lazy" />
  <figcaption>Overall Design (Image by author)</figcaption>
</figure>

This is a high-level diagram of different components used in the TTS system. The input to our model is text, which passes through several blocks and eventually is converted to audio. Let’s understand what each of these blocks contributes to the process.

### Preprocessor

- **Tokenize:** Tokenize a sentence into words.
- **Phonemes/Pronunciation:** It breaks input text into phonemes, based on their pronunciation. For example, “Hello, have a good day” converts to HH AH0 L OW1, HH AE1 V AH0 G UH1 D D EY1.
- **Phoneme duration:** Represents the total time taken by each phoneme in the audio.
- **Pitch:** Key feature to convey emotions, it greatly affects the speech prosody.
- **Energy:** Indicates frame-level magnitude of mel-spectrograms and directly affects the volume and prosody of speech.

The Linguistic feature only contains phonemes. Energy, pitch, and duration are actually used to train the energy predictor, the pitch predictor, and the duration predictor respectively, which are used by the model to get a more natural output.

### Encoder

<figure>
  <img src="/images/blog/text-to-speech-explained/02.png" alt="Encoder block that takes the linguistic feature as input and outputs the latent feature" width="524" height="322" loading="lazy" />
  <figcaption>Encoder (Image by author)</figcaption>
</figure>

<figure>
  <img src="/images/blog/text-to-speech-explained/03.png" alt="Two diagrams: an extra network predicts pitch, energy or duration from the latent feature, and an addition or concatenation step combines these with the latent feature into the latent processed feature" width="1251" height="341" loading="lazy" />
  <figcaption>Other processing (Image by author)</figcaption>
</figure>

The encoder inputs Linguistic features (Phonemes) and outputs an n-dimensional embedding. This embedding between the encoder and decoder is known as the latent feature. Latent features are crucial because other features like speaker embedding (will be explained in the [coming blog](/blog/multi-speaker-text-to-speech/)) are concatenated with these and passed to the decoder. Furthermore, the latent features are also used for the prediction of energy, pitch, and duration which in turn play a crucial role in controlling the naturalness of the audio.

### Decoder

<figure>
  <img src="/images/blog/text-to-speech-explained/04.png" alt="Decoder block that takes the latent processed feature as input and outputs the acoustic feature" width="495" height="325" loading="lazy" />
  <figcaption>Decoder (Image by author)</figcaption>
</figure>

The decoder is used to convert information embedded in the Latent processed feature to the Acoustic feature i.e. Mel-spectrogram.

But why output mel-spectrograms instead of directly producing the speech/audio from the decoder?

This is because audio contains more variance information (e.g., phase) than Mel-spectrograms. This causes a larger information gap between the input and output for text-to-audio as compared to text-to-spectrogram generation. Hence, Mel-spectrograms are preferred.

### Vocoder

<figure>
  <img src="/images/blog/text-to-speech-explained/05.png" alt="Vocoder block that takes the acoustic feature as input and outputs a waveform" width="545" height="296" loading="lazy" />
  <figcaption>Vocoder (Image by author)</figcaption>
</figure>

It converts the Acoustic feature (Mel-spectrogram) to waveform output (audio). It can be done using a mathematical model like Griffin-Lim or we can also train a neural network to learn the mapping from mel-spectrogram to waveforms. In reality, learning-based methods usually outperform the Griffin-Lim method.

So instead of directly predicting waveform using the decoder, we split this complex and sophisticated task into two stages, first predicting mel-spectrogram from Latent processed features and then generating audio using mel-spectrogram.

Now you are acquainted with all the basic components used in a TTS system. We can conclude that you are all set to read and learn from sophisticated research papers like FastSpeech, Tacotron, WaveNet, etc. To get a feel of how TTS performs practically, check out a few audio samples [here](https://speechresearch.github.io/fastspeech2/).

Giving you a peek of what the [next blog](/blog/multi-speaker-text-to-speech/) contains, we know how to generate audio of a particular speaker from text, but how can we generate audio of different speakers for a piece of text? We cannot just dump the data related to all the speakers in the current setting of model architecture because the model will get confused with this one-to-many mapping (one text to multi-speaker mapping). This will cause the model to produce audio that has been averaged out across speakers; this will not be clearly audible or understandable.

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/text-to-speech-explained-from-basic-498119aa38b5).*
