# Video Captioner

A comprehensive Python library for adding captions to videos with advanced styling and effects. This tool provides speech-to-text transcription, subtitle generation, and video overlay capabilities in a single, easy-to-use package.

## Features

- **Speech-to-Text Transcription**: Uses Vosk for accurate speech recognition
- **Multiple Subtitle Formats**: Generates both SRT and ASS subtitle files
- **Advanced Styling**: Custom fonts, animations, and visual effects
- **Image Overlays**: Add images with blur backgrounds and smooth transitions
- **FFmpeg Integration**: Fast video processing with hardware acceleration
- **Flexible API**: Both programmatic and command-line interfaces

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd video-captioner
```

2. Install dependencies:
```bash
pip install -r requirements_captioner.txt
```

3. Download Vosk model (required for transcription):
```bash
# Download the English model (recommended)
wget https://alphacephei.com/vosk/models/vosk-model-en-us-0.42-gigaspeech.zip
unzip vosk-model-en-us-0.42-gigaspeech.zip
```

## Quick Start

### Command Line Usage

Basic transcription and captioning:
```bash
python video_captioner.py input_video.mp4 -o output_with_captions.mp4
```

Transcription only:
```bash
python video_captioner.py input_video.mp4 --transcribe-only
```

Use FFmpeg for faster processing:
```bash
python video_captioner.py input_video.mp4 --ffmpeg
```

### Programmatic Usage

```python
from video_captioner import VideoCaptioner

# Initialize the captioner
captioner = VideoCaptioner("input_video.mp4")

# Process video with captions
output_file = captioner.process_video(output_path="output_with_captions.mp4")
print(f"Video saved to: {output_file}")
```

### Advanced Usage with Image Overlays

```python
from video_captioner import VideoCaptioner

# Define image overlays
images = [
    {
        "entity": "car",
        "image_path": "car_image.jpg"
    },
    {
        "entity": "building", 
        "image_path": "building_image.jpg"
    }
]

# Initialize and process
captioner = VideoCaptioner("input_video.mp4")
output_file = captioner.process_video(images=images)
```

## API Reference

### VideoCaptioner Class

Main class for video captioning operations.

#### `__init__(video_path, model_path="vosk-model-en-us-0.42-gigaspeech")`
Initialize the captioner with a video file and optional Vosk model path.

#### `transcribe_video()`
Transcribe the video and generate subtitle files.
- **Returns**: Path to folder containing generated files

#### `add_captions_to_video(transcript_folder, images=None, output_path="output_with_captions.mp4", use_ffmpeg=True)`
Add captions to the video.
- **transcript_folder**: Path to folder with transcript files
- **images**: List of image overlay dictionaries (optional)
- **output_path**: Output video file path
- **use_ffmpeg**: Use FFmpeg for faster processing
- **Returns**: Path to output video file

#### `process_video(images=None, output_path="output_with_captions.mp4")`
Complete video processing pipeline.
- **images**: List of image overlays (optional)
- **output_path**: Output video file path
- **Returns**: Path to output video file

### VideoTranscriber Class

Handles speech-to-text transcription.

#### `extract_transcript()`
Extract transcript from video and generate subtitle files.

### VideoOverlay Class

Handles video overlay operations.

#### `generate_overlay_transcript()`
Generate text clips for transcript overlay.

#### `generate_overlay_images()`
Generate image overlays with blur backgrounds.

#### `overlay_captions(text_clips)`
Overlay text clips onto video.

### CaptionEffects Class

Handles ASS subtitle effects and styling.

#### `add_effects_to_ass_file(file_path, effect)`
Add visual effects to ASS subtitle files.

## Configuration

### Vosk Models

The library supports various Vosk models. Download the appropriate model for your language:

- **English (US)**: `vosk-model-en-us-0.42-gigaspeech` (recommended)
- **English (UK)**: `vosk-model-en-gb-0.15`
- **Multilingual**: `vosk-model-multilang-0.22`

### Custom Fonts

Place custom fonts in a `lemon_milk/` directory for styled captions. The library will fall back to system fonts if custom fonts are not available.

## Output Files

The library generates several output files:

- `captions.srt`: Standard SRT subtitle file
- `captions.ass`: Advanced SRT Alpha subtitle file with effects
- `transcript.txt`: Plain text transcript
- `words.json`: Word-level timing data
- `overlayed_final.mp4`: Final video with captions

## Requirements

- Python 3.7+
- FFmpeg (for video processing)
- Vosk model files
- Sufficient disk space for temporary files

## Troubleshooting

### Common Issues

1. **FFmpeg not found**: Install FFmpeg and ensure it's in your PATH
2. **Vosk model not found**: Download and extract the model to the correct path
3. **Memory issues**: Process shorter video segments or increase available RAM
4. **Audio format issues**: Ensure input video has compatible audio format

### Performance Tips

- Use `--ffmpeg` flag for faster processing
- Process videos in smaller segments for large files
- Ensure sufficient disk space for temporary files
- Use SSD storage for better performance

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Vosk for speech recognition
- MoviePy for video processing
- FFmpeg for video manipulation
- The open-source community for various dependencies
