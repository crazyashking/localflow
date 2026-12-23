# Training a wake word

This is how `models/wake/custom/hey_flow.onnx` was made, and how to make one for
another phrase. The app does not need any of it.

It takes an NVIDIA GPU, about 30 GB of disk, and its own virtualenv, because the
training packages conflict with the versions the app is pinned to. Those packages
and downloads are not pinned, so a second run will not give exactly the same model.

## Steps

1. **Set up.** This installs the packages and downloads the data:

   ```powershell
   powershell -ExecutionPolicy Bypass -File training\setup.ps1 -Full
   ```

2. **Describe the phrase.** Copy `configs/hey_flow.yml` to `configs/my_phrase.yml` and change
   `target_phrase`, `model_name` and `custom_negative_phrases`. The last one lists
   ordinary speech that sounds like the phrase, for the model to reject.

3. **Train.** Use `train.py`, which patches openWakeWord's trainer to run on
   Windows:

   ```powershell
   training\.venv\Scripts\python.exe training\train.py `
       --training_config training\configs\my_phrase.yml `
       --generate_clips --augment_clips --train_model
   ```

   This speaks the phrase in many synthetic voices, mixes in echo and background
   noise, and fits the model on the result.

4. **Install it.** Copy `training/output/my_phrase.onnx` to `models/wake/custom/`
   and set it in `settings.json`:

   ```json
   { "wake_word": true, "wake_phrase": "my_phrase" }
   ```

5. **Measure it.** First with the clips held back from training, then in your own
   room for an hour without saying the phrase:

   ```powershell
   .\.venv\Scripts\python.exe training\evaluate.py my_phrase
   .\.venv\Scripts\python.exe tools\wake_meter.py --phrase my_phrase --minutes 60
   ```

## The data

| what | used for | size |
|---|---|---|
| [piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) | speaking the phrase | 0.2 GB |
| [openWakeWord features](https://huggingface.co/datasets/davidscripka/openwakeword_features) | 2,000 hours of audio without the phrase | 17 GB |
| [MIT impulse responses](https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses) | room echo | 10 MB |
| [AudioSet](https://huggingface.co/datasets/agkphysics/AudioSet) | background noise | 3 GB |

Check the licences before using a model commercially. The openWakeWord features
are CC BY-NC-SA 4.0.

## How "hey flow" measures

From `evaluate.py`, with 500 clips of the phrase, 500 of similar phrases, and 10.7
hours of other audio:

| `wake_threshold` | detected | similar phrases accepted | false starts |
|---|---|---|---|
| 0.5 | 99.4% | 1.8% | 5 |
| **0.6** (default) | 99.2% | 1.4% | 4 |
| 0.7 | 98.8% | 1.2% | 3 |
| 0.8 | 98.4% | 1.2% | 1 |

The clips are synthetic voices like the ones it was trained on, so expect less from
real people. In an informal test at 0.8, it worked every time for the person who
tuned it and never for four others, which is why the default is 0.6.
