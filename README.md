# LocalFlow

Push-to-talk dictation for Windows that runs entirely on your own machine. Hold a
key, speak, and let go: the text appears wherever your cursor is. There is no
account and no cloud service, and once the speech model is downloaded it works
offline.

![The capsule: a flat line at rest, moving bars while you speak](docs/media/capsule.gif)

- **Hold a key or say "hey flow".** The wake word is off until you turn it on.
- **Works in any app** that accepts typing, including terminals.
- **Fast on a GPU, usable without one.** It picks the device and the model itself.
- **Shows what it is doing** with a small capsule and a glow around the screen edge.
- **Keeps a transcript** of everything you dictate, as dated markdown files.

## Requirements

| | |
|---|---|
| Windows | 10 or 11, 64-bit |
| Python | 3.14, 64-bit. The pinned packages are built for this version. |
| Visual C++ | The [redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist), which many PCs already have: `winget install Microsoft.VCRedist.2015+.x64` |
| GPU | Optional: an NVIDIA RTX card with 4 GB, and driver 528.33 or newer |
| Disk | About 4.5 GB with a GPU, 1 GB without |

## Install

Open PowerShell. If you do not have Git and Python 3.14 yet, install them:

```powershell
winget install --id Git.Git -e
winget install --id Python.Python.3.14 -e
```

Close PowerShell and open it again so that it finds them. Then download LocalFlow:

```powershell
git clone https://github.com/crazyashking/localflow
cd localflow
py -3.14 -m venv .venv
```

Then install the packages. Use `requirements-cpu.txt` instead if you have no NVIDIA
card, which saves about 2 GB:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --require-hashes --only-binary=:all:
```

Check that the model runs. This downloads it the first time (1.6 GB on a GPU, 0.5 GB
without):

```powershell
.\.venv\Scripts\python.exe gate_check.py
```

To update later, run `git pull` and the install command again. Your settings are kept.

## Use

```powershell
.\.venv\Scripts\python.exe -m localflow
```

Click where you want the text, hold **Right Ctrl**, speak, and let go. To quit, close
the console window. To start it again from a new PowerShell window, run `cd localflow`
first, then the command above.

| The capsule | means |
|---|---|
| ![idle](docs/media/capsule-idle.png) | waiting |
| ![listening](docs/media/capsule-listening.png) | recording, and hearing nothing |
| ![speaking](docs/media/capsule-speaking.png) | recording your voice |
| ![transcribing](docs/media/capsule-transcribing.png) | turning it into text |

Drag the capsule to move it. The glow uses the same colours:

![The glow around the screen edge turns pink with speech and amber while transcribing](docs/media/edge-glow.gif)

**Wake word.** Quit LocalFlow and run `notepad settings.json`. Change `"wake_word"` to
`true`, save, start LocalFlow again, and say "hey flow". The recording ends after two
seconds of silence, or when you tap the hotkey. If it ignores you, or starts on its own,
see [Troubleshooting](#troubleshooting).

**Start with Windows.** Set `"start_on_login": true` and start LocalFlow once. It adds a
shortcut to your Startup folder, and removes it when you set this back to `false`.

## Performance

Measured on 23 December 2026 with an RTX 5060 Ti and an i7-14700K:

| | model | 6 seconds of speech | 77 seconds of speech |
|---|---|---|---|
| GPU | `large-v3-turbo` | 0.2 s | 1.9 s |
| CPU | `small.en` | 1.3 s | 14.5 s |
| CPU | `base.en` | 0.6 s | 15.5 s |

A laptop CPU will be slower. `base.en` only gains on short sentences, because on long
dictation it doubts more of its own results and decodes them again. On a GPU, LocalFlow
uses about 2.2 GB of video memory and 0.8 GB of RAM.

## Settings

The first start creates `settings.json` in the project folder. Changes take effect the
next time LocalFlow starts. To edit it, run `notepad settings.json` in that folder.

| setting | default | |
|---|---|---|
| `hotkey_vk` | `163` | [Key code](https://learn.microsoft.com/windows/win32/inputdev/virtual-key-codes) to hold. 163 is Right Ctrl, 165 is Right Alt, 145 is Scroll Lock. |
| `hotkey_suppress` | `true` | Hide the hotkey from other programs. Set it to `false` if you use that key in shortcuts. |
| `start_on_login` | `false` | Start with Windows. |
| `input_device` | `null` | Microphone: part of its name, or `null` for the Windows default. |
| `max_seconds` | `600` | Longest recording. |
| `min_seconds` | `0.3` | Anything shorter is treated as an accidental tap. |
| `mic_level_ceiling` | `0.14` | Loudness that fills the meter. Lower it if the bars barely move. It also sets how loud speech has to be to keep a wake word recording open. |
| **Speech** | | |
| `device` | `"auto"` | `"auto"`, `"cuda"` or `"cpu"`. `"cuda"` refuses to start without a working GPU. |
| `model` | `"auto"` | `"large-v3-turbo"`, `"small"`, `"small.en"`, `"base"` or `"base.en"`. |
| `language` | `"en"` | A language code, or `null` to detect it. |
| `beam_size` | `5` | Lower is faster and slightly less accurate. |
| **Text** | | |
| `inject_method` | `"auto"` | `"type"`, `"paste"`, or `"auto"` to paste long text and type the rest. |
| `paste_threshold_chars` | `120` | Length at which `"auto"` pastes. |
| `save_transcripts` | `true` | Keep a transcript. |
| `transcript_dir` | `%USERPROFILE%\Documents\LocalFlow\transcripts` | Where to keep it. Write out the full path if you change it. |
| **Wake word** | | |
| `wake_word` | `false` | Listen for the phrase. |
| `wake_phrase` | `"hey_flow"` | Also `"hey_jarvis"`, `"alexa"`, `"hey_mycroft"`, or a [phrase you train](training/README.md). |
| `wake_threshold` | `0.6` | How sure the detector has to be, from 0 to 1. |
| `wake_patience` | `2` | For how many 80 ms frames in a row. |
| `wake_debounce_seconds` | `3.0` | Pause before it can trigger again. |
| `wake_check` | `true` | Have Whisper confirm "hey flow", so that "hey plow" and "hey glow" do not start a recording. Takes 0.2 seconds on a GPU. |
| `wake_preroll_seconds` | `0.3` | How far back the recording starts, up to 2 seconds. Raise it if your first word is cut off, lower it if "hey flow" shows up in the text. |
| `wake_end_mode` | `"both"` | What ends the recording: `"silence"`, `"hotkey"` or `"both"`. |
| `wake_endpoint_silence` | `2.0` | Seconds of silence that end it. |
| **Capsule and glow** | | |
| `overlay` | `true` | Show the capsule. |
| `overlay_opacity` | `0.78` | From 0.35 to 1. |
| `overlay_bottom_margin` | `130` | Distance from the bottom of the screen, until you drag it. |
| `overlay_x`, `overlay_y` | `null` | Where you dragged it. `null` resets it. |
| `glow` | `true` | Show the glow. |
| `glow_opacity` | `0.85` | From 0 to 1. |
| `glow_thickness` | `0.11` | As a fraction of the screen's shorter side. |
| `glow_monitors` | `"primary"` | Or `"all"`. |
| `glow_sweep_from` | `"left"` | Where the light enters: an edge, or a corner such as `"top-left"`. |
| `glow_sweep_seconds` | `0.7` | How long it takes to cross the screen. 0 fades in instead. |
| `glow_linger_seconds` | `2.0` | How long it stays after the text appears. |

## Troubleshooting

`doctor.py` checks the microphone, the hotkey and typing one at a time, and says what to
fix:

```powershell
.\.venv\Scripts\python.exe doctor.py
```

- **Nothing appears.** Text goes to the window that has focus, so click into it first.
  Windows does not let a normal program type into one running as administrator.
- **The wake word ignores you, or starts on its own.** Run the command below and say
  the phrase to see your scores, then set `wake_threshold` just below them. If the
  LocalFlow window says it ignored a real "hey flow", set `wake_check` to `false`. A
  recording that starts by itself is discarded if nobody speaks.

  ```powershell
  .\.venv\Scripts\python.exe tools\wake_meter.py
  ```

- **It is slow without a GPU.** Set `"model": "base.en"`, which is about twice as fast on
  short sentences and less accurate.
- **Text is typed when you expected a paste.** `"auto"` does not paste over an image, files
  or formatted text on the clipboard, because it could not put them back.

## Privacy

Audio is processed in memory and never written to disk. The microphone stays open while
LocalFlow runs, so that recording starts the moment you press the key. Between recordings
only the last two seconds are held in memory, or the last ten with the wake word on.

What you dictate is saved as plain text in the transcripts folder. Set `save_transcripts`
to `false` to keep nothing.

LocalFlow uses the network only to download models: the speech model from Hugging Face,
pinned to an exact commit, and the wake word models from GitHub, checked against pinned
SHA256 digests.

The keyboard hook sees every key press, which is how it knows when you let go. It compares
each one with your hotkey and does not store or log any.

Text that is pasted (120 characters or more, by default) also appears in Windows clipboard
history (Win+V) if you have that turned on, and is marked not to sync to your other devices.
Ctrl+V still pastes whatever you copied last.

To uninstall, set `start_on_login` to `false` and start LocalFlow once, then delete this
folder, `%USERPROFILE%\Documents\LocalFlow`, and the folders with `faster-whisper` in
their name in `%USERPROFILE%\.cache\huggingface\hub`.

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install pytest ruff
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest               # logic only, a few seconds
.\.venv\Scripts\python.exe -m pytest -m model      # transcribes speech
.\.venv\Scripts\python.exe -m pytest -m desktop    # opens windows, uses the microphone, keyboard and clipboard
```

| | |
|---|---|
| `localflow/app.py` | Connects everything. Start here. |
| `localflow/hotkey.py`, `inject.py` | Keyboard hook, and typing or pasting text |
| `localflow/audio.py`, `endpoint.py`, `wake.py` | Microphone, end of speech, wake word |
| `localflow/asr.py`, `models.py`, `cuda.py` | Transcription, model and device choice |
| `localflow/overlay.py`, `glow.py`, `indicator.py` | The capsule, the glow, and what they share |
| `localflow/config.py`, `history.py`, `autostart.py` | Settings, transcripts, starting with Windows |
| `tools/` | A preview of the capsule and glow, and the wake word meter |
| `training/` | How the "hey flow" model was made, and how to train your own |

Every package the app uses is pinned to a version and SHA256. `--require-hashes` rejects
anything else, and `--only-binary=:all:` means no package runs a setup script during
install.

## License

LocalFlow is [MIT licensed](LICENSE). What it uses has its own terms:

- [Whisper](https://github.com/openai/whisper) and
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper) are MIT.
- [openWakeWord](https://github.com/dscripka/openWakeWord) is Apache 2.0, but its
  pretrained models are **CC BY-NC-SA 4.0, which does not allow commercial use**. The wake
  word needs them. `hey_flow.onnx` was trained with data under the same licence, so treat
  it the same way. Dictation with the hotkey uses none of these.
- The NVIDIA libraries in `requirements.txt` are proprietary, under NVIDIA's own licence.
