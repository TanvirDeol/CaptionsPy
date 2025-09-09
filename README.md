# Video Captioner

A simple Python tool for adding captions to videos with speech-to-text transcription and styling.

## Features

- Speech-to-text transcription using Vosk
- SRT subtitle generation
- Custom fonts and visual effects
- FFmpeg and MoviePy rendering options

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download Vosk model (required):
```bash
wget https://alphacephei.com/vosk/models/vosk-model-en-us-0.42-gigaspeech.zip
unzip vosk-model-en-us-0.42-gigaspeech.zip
```

## Usage

Basic usage:
```bash
python video_captioner.py input_video.mp4
```

With custom output:
```bash
python video_captioner.py input_video.mp4 -o output_with_captions.mp4
```

Use MoviePy instead of FFmpeg:
```bash
python video_captioner.py input_video.mp4 --moviepy
```

## Troubleshooting

**"No such file or directory: 'vosk-model-en-us-0.42-gigaspeech'"**
- Download the Vosk model as shown in Installation

**"FFmpeg not found"**
- Install FFmpeg: `brew install ffmpeg` (macOS) or `sudo apt install ffmpeg` (Linux)

**"MoviePy Error: creation of None failed"**
- Use `--ffmpeg` flag: `python video_captioner.py input_video.mp4 --ffmpeg`

## License

MIT License
