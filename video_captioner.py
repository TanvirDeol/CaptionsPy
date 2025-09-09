"""
Simple Video Captioner - Basic video captioning with speech-to-text

This module provides basic video captioning functionality:
- Speech-to-text transcription using Vosk
- SRT subtitle generation
- Simple text overlay on video

CLI Usage:
    python video_captioner.py input_video.mp4
    python video_captioner.py input_video.mp4 -o output_video.mp4
    python video_captioner.py input_video.mp4 -m /path/to/vosk/model
    python video_captioner.py input_video.mp4 --ffmpeg  # Use FFmpeg (default, better styling)
    python video_captioner.py input_video.mp4 --moviepy  # Use MoviePy (more control)

Author: Video Processing Team
License: MIT
"""

import os
import sys
import datetime
import json
import wave
import argparse
import subprocess
import shlex
from typing import List, Dict, Tuple

# Third-party imports
import moviepy.editor as mp
from moviepy.editor import VideoFileClip, TextClip, CompositeVideoClip
import scipy.io.wavfile as wav
import srt
from vosk import Model, SetLogLevel, KaldiRecognizer
import pysubs2


class CaptionEffects:
    """Handles ASS subtitle effects and styling."""
    
    @staticmethod
    def add_effects_to_ass_file(file_path: str, effect: str) -> None:
        """
        Add visual effects to ASS subtitle files.
        
        Args:
            file_path: Path to the ASS file
            effect: Effect string to add (e.g., "\\move(100,100,200,200)")
        """
        with open(file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()

        with open(file_path, 'w', encoding='utf-8') as file:
            in_events_section = False
            for line in lines:
                if line.strip() == "[Events]":
                    in_events_section = True
                
                if in_events_section and line.startswith("Dialogue:"):
                    parts = line.split(",", 9)
                    if len(parts) == 10:
                        parts[9] = f"{effect}" + parts[9]
                        line = ",".join(parts)
                
                file.write(line)


def transcribe_audio(audio_path: str, model_path: str) -> Tuple[str, List[Dict], str]:
    """Convert speech to text using Vosk."""
    # Load model
    SetLogLevel(-1)
    model = Model(model_path=model_path)
    
    # Read audio file
    sample_rate, stereo_data = wav.read(audio_path)
    
    # Convert stereo to mono
    if len(stereo_data.shape) > 1:
        mono_data = (stereo_data[:, 0] + stereo_data[:, 1]) / 2
    else:
        mono_data = stereo_data
    
    mono_data = mono_data.astype("int16")
    
    # Save mono audio
    mono_audio_path = "mono_audio.wav"
    wav.write(mono_audio_path, sample_rate, mono_data)
    
    # Transcribe
    wf = wave.open(mono_audio_path, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)
    
    results = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            results.append(rec.Result())
    results.append(rec.FinalResult())
    
    # Process results
    subs = []
    total_words = []
    words_per_line = 2
    
    for res in results:
        jres = json.loads(res)
        if "result" not in jres:
            continue
        words = jres["result"]
        total_words.extend(words)
        
        for j in range(0, len(words), words_per_line):
            line = words[j:j + words_per_line]
            s = srt.Subtitle(
                index=len(subs),
                content=" ".join([l["word"] for l in line]),
                start=datetime.timedelta(seconds=line[0]["start"]),
                end=datetime.timedelta(seconds=line[-1]["end"]),
            )
            subs.append(s)
    
    transcript = " ".join([s.content for s in subs])
    subtitle = srt.compose(subs)
    
    # Clean up
    wf.close()
    os.remove(mono_audio_path)
    
    return transcript, total_words, subtitle


def convert_srt_to_ass(srt_file: str, ass_file: str) -> None:
    """Convert SRT subtitle file to ASS format."""
    subs = pysubs2.load(srt_file, encoding="utf-8")
    subs.save(ass_file)


def add_captions_to_video(video_path: str, words: List[Dict], output_path: str, 
                         use_ffmpeg: bool = True) -> None:
    """Add captions to video using either MoviePy or FFmpeg."""
    if use_ffmpeg:
        # Use FFmpeg for better performance and styling
        add_captions_ffmpeg(video_path, words, output_path)
    else:
        # Use MoviePy for more control
        add_captions_moviepy(video_path, words, output_path)


def add_captions_ffmpeg(video_path: str, words: List[Dict], output_path: str) -> None:
    """Add captions using FFmpeg with ASS subtitles."""
    # Create SRT file first
    srt_content = []
    for i, word_data in enumerate(words):
        start_time = word_data["start"]
        end_time = word_data["end"]
        text = word_data["word"]
        
        # Convert seconds to SRT time format
        start_srt = f"{int(start_time//3600):02d}:{int((start_time%3600)//60):02d}:{int(start_time%60):02d},{int((start_time%1)*1000):03d}"
        end_srt = f"{int(end_time//3600):02d}:{int((end_time%3600)//60):02d}:{int(end_time%60):02d},{int((end_time%1)*1000):03d}"
        
        srt_content.append(f"{i+1}")
        srt_content.append(f"{start_srt} --> {end_srt}")
        srt_content.append(text)
        srt_content.append("")
    
    # Write SRT file
    with open("temp_captions.srt", "w", encoding="utf-8") as f:
        f.write("\n".join(srt_content))
    
    # Convert to ASS for better styling
    convert_srt_to_ass("temp_captions.srt", "temp_captions.ass")
    
    # Add effects to ASS file
    CaptionEffects.add_effects_to_ass_file("temp_captions.ass",
        "{\\move(192,144,192,140,0,50)\\fnFutura\\shad(1)\\1c&H00FFFF&\\an30\\fscx30\\fscy30\\t(0,100,0.5,\\fscx60\\fscy60)}")
    
    # Use FFmpeg to add subtitles with custom styling
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", "subtitles=temp_captions.ass:force_style='Spacing=0.8,BorderStyle=1,Outline=0,Bold=-1'",
        "-c:a", "copy", output_path
    ]
    
    subprocess.run(cmd, check=True)
    
    # Clean up
    os.remove("temp_captions.srt")
    os.remove("temp_captions.ass")


def add_captions_moviepy(video_path: str, words: List[Dict], output_path: str) -> None:
    """Add captions using MoviePy with custom fonts and styling."""
    video = VideoFileClip(video_path)
    text_clips = []
    
    # Use custom font if available
    custom_font_path = 'lemon_milk/LEMONMILK-Bold.otf'
    if not os.path.exists(custom_font_path):
        custom_font_path = None
    
    # Create text clips for each word with styling
    for word_data in words:
        text = word_data["word"]
        start_time = word_data["start"]
        end_time = word_data["end"]
        
        # Main text clip
        txt_clip = TextClip(
            text,
            fontsize=60,
            font=custom_font_path,
            color='#FCDD03',
            size=video.size,
            method='caption',
            align="center"
        )
        
        # Shadow clip
        shadow = TextClip(
            text,
            fontsize=60,
            font=custom_font_path,
            color='#000000',
            size=video.size,
            method='caption',
            align="center"
        )
        
        # Animation function
        def pop_animation(t):
            pop_duration = 0.1
            if t < pop_duration:
                return 0.6 + 0.6 * (1 - (pop_duration - t) / pop_duration)
            else:
                return 1.0
        
        # Position clips
        txt_clip = txt_clip.set_position((0, 0))
        shadow = shadow.set_position((3, 3))
        
        # Combine shadow and text
        combined = CompositeVideoClip([shadow, txt_clip])
        combined = (combined
                   .set_start(start_time)
                   .set_end(end_time)
                   .set_position(("center", "center"))
                   .resize(lambda t: pop_animation(t))
                   )
        
        text_clips.append(combined)
    
    # Composite video with text
    final_video = CompositeVideoClip([video] + text_clips)
    final_video.write_videofile(output_path, codec="libx264", audio_codec="aac")
    
    # Clean up
    video.close()
    final_video.close()


def process_video(video_path: str, model_path: str = "vosk-model-en-us-0.42-gigaspeech", 
                 output_path: str = "output_with_captions.mp4", use_ffmpeg: bool = True) -> str:
    """Complete video processing pipeline."""
    print("Extracting audio...")
    # Extract audio
    video = VideoFileClip(video_path)
    audio_path = "temp_audio.wav"
    if video.audio:
        video.audio.write_audiofile(audio_path, verbose=False, logger=None)
    video.close()
    
    print("Transcribing audio...")
    # Transcribe
    transcript, words, subtitle = transcribe_audio(audio_path, model_path)
    
    # Save subtitle file
    with open("captions.srt", "w", encoding="utf-8") as f:
        f.write(subtitle)
    
    print("Adding captions to video...")
    # Add captions
    add_captions_to_video(video_path, words, output_path, use_ffmpeg)
    
    # Clean up
    os.remove(audio_path)
    
    print(f"Video processing complete. Output saved to: {output_path}")
    return output_path


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(description="Simple Video Captioner")
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument("-o", "--output", default="output_with_captions.mp4", help="Output video path")
    parser.add_argument("-m", "--model", default="vosk-model-en-us-0.42-gigaspeech", help="Vosk model path")
    parser.add_argument("--ffmpeg", action="store_true", help="Use FFmpeg for caption overlay (faster, better styling)")
    parser.add_argument("--moviepy", action="store_true", help="Use MoviePy for caption overlay (more control)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video_path):
        print(f"Error: Video file '{args.video_path}' not found.")
        sys.exit(1)
    
    # Determine which method to use
    use_ffmpeg = args.ffmpeg or not args.moviepy  # Default to FFmpeg unless MoviePy is explicitly requested
    
    process_video(args.video_path, args.model, args.output, use_ffmpeg)


if __name__ == "__main__":
    main()