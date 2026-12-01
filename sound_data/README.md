# Valentini / VoiceBank-DEMAND dataset

Source: Valentini-Botinhao, C. (2017), *Noisy speech database for training speech
enhancement algorithms and TTS models*, University of Edinburgh DataShare.

Dataset page and download:
<https://doi.org/10.7488/ds/2117>

Download and extract the **48 kHz 56-speaker training set** and the test set,
including both clean and noisy recordings. This project uses the 56-speaker
training archive, not the smaller 28-speaker variant.

The expected layout is:

```text
sound_data\
  clean_trainset_56spk_wav\    *.wav
  noisy_trainset_56spk_wav\    *.wav
  clean_testset_wav\          *.wav
  noisy_testset_wav\          *.wav
```

Avoid an extra nesting level when extracting. Clean and noisy WAV filenames
must match. Follow the source dataset's licence and attribution requirements.

This branch contains only the original TXT metadata and this download guide,
not the WAV files. The 28-speaker TXT log is retained as source metadata; it is
not the training split used by these models.

After downloading, run `python prepare_data.py` from `..\nn_denoise` to create
the 16 kHz cache. The supplied `..\nn_denoise\splits.json` defines the splits
used by the saved experiments.
