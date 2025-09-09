"""
Video Captioner - A comprehensive video captioning solution

This module provides complete video captioning functionality including:
- Speech-to-text transcription using Vosk
- SRT and ASS subtitle generation with timing
- Video overlay with custom fonts and animations
- Image overlay integration with blur backgrounds
- FFmpeg-based video processing and effects

Author: Video Processing Team
License: MIT
"""

import os
import sys
import datetime
import json
import logging
import wave
import argparse
import uuid
import re
import shlex
import subprocess
import random
from typing import List, Dict, Tuple, Optional

# Third-party imports
import moviepy.editor as mp
from moviepy.editor import VideoFileClip, TextClip, ImageClip, CompositeVideoClip, concatenate_videoclips
from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip
import scipy.io.wavfile as wav
import srt
from vosk import Model, SetLogLevel, KaldiRecognizer
import pysubs2
from PIL import Image
import numpy as np
import cv2


class PrintSuppressor:
    """Context manager to suppress print statements during execution."""
    
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


def suppress_prints(func):
    """Decorator to suppress print statements during function execution."""
    def wrapper(*args, **kwargs):
        with PrintSuppressor():
            return func(*args, **kwargs)
    return wrapper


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


class VideoTranscriber:
    """Handles speech-to-text transcription using Vosk."""
    
    def __init__(self, video_path: str, model_path: str = "vosk-model-en-us-0.42-gigaspeech"):
        """
        Initialize the transcriber.
        
        Args:
            video_path: Path to the input video file
            model_path: Path to the Vosk model directory
        """
        self.video_path = video_path
        self.model_path = model_path
        
        # Set up logging
        SetLogLevel(-1)
        self.model = Model(model_path=model_path)
        logging.info("Speech-to-text setup complete")
        
        # Create unique folder for this transcription session
        video_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        os.makedirs(f"{video_id}", exist_ok=True)
        
        self.folder_path = video_id
        self.audio = f"{video_id}/audio.wav"
        self.mono_audio = f"{video_id}/mono_audio.wav"
        self.transcript = f"{video_id}/transcript.txt"
        self.words = f"{video_id}/words.json"
        self.subtitles = f"{video_id}/captions.srt"
    
    def load_data(self) -> List[Dict]:
        """Load previously saved word data."""
        try:
            with open(self.words, "r") as json_file:
                words = json.load(json_file)
        except FileNotFoundError:
            words = []
        return words
    
    def save_data(self, data: List[Dict]) -> None:
        """Save word data to file."""
        with open(self.words, "w") as json_file:
            json.dump(data, json_file)
    
    def extract_transcript(self) -> str:
        """
        Extract transcript from video and generate subtitle files.
        
        Returns:
            Path to the folder containing generated files
        """
        # Extract audio from video
        if self.video_path:
            with PrintSuppressor():
                my_clip = mp.VideoFileClip(self.video_path)
                if my_clip.audio:
                    my_clip.audio.write_audiofile(self.audio, verbose=False, logger=None)
                my_clip.close()

        # Transcribe audio file
        transcript, words, subtitle = self.handle_speech_2_text()

        # Save transcript
        with open(self.transcript, "w+") as fil:
            fil.write(transcript)

        # Save words to file
        self.save_data(words)

        # Save subtitles
        with open(self.subtitles, "w+", encoding="utf8") as f:
            f.writelines(subtitle)
        
        return self.folder_path
    
    def handle_speech_2_text(self) -> Tuple[str, List[Dict], str]:
        """
        Convert speech to text using Vosk.
        
        Returns:
            Tuple of (transcript, words, subtitle_content)
        """
        sample_rate, stereo_data = wav.read(self.audio)

        # Convert stereo to mono
        if len(stereo_data.shape) > 1:
            left_channel = stereo_data[:, 0]
            right_channel = stereo_data[:, 1]
            mono_data = (left_channel + right_channel) / 2
        else:
            mono_data = stereo_data

        # Convert to integer type
        mono_data = mono_data.astype("int16")

        # Save mono WAV file
        wav.write(self.mono_audio, sample_rate, mono_data)

        wf = wave.open(self.mono_audio, "rb")
        if (
            wf.getnchannels() != 1
            or wf.getsampwidth() != 2
            or wf.getcomptype() != "NONE"
        ):
            logging.error("Audio file must be WAV format mono PCM.")
            return "", "", ""

        rec = KaldiRecognizer(self.model, wf.getframerate())
        rec.SetWords(True)
        rec.SetPartialWords(True)

        results = []
        subs = []
        
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                results.append(rec.Result())
        results.append(rec.FinalResult())

        WORDS_PER_LINE = 2
        total = []
        total_words = []
        
        for res in results:
            jres = json.loads(res)
            if not "result" in jres:
                continue
            words = jres["result"]
            total_words.extend(words)
            
            for j in range(0, len(words), WORDS_PER_LINE):
                line = words[j : j + WORDS_PER_LINE]
                s = srt.Subtitle(
                    index=len(subs),
                    content=(" ".join([l["word"] for l in line])),
                    start=datetime.timedelta(seconds=line[0]["start"]),
                    end=datetime.timedelta(seconds=line[-1]["end"]),
                )
                total.append(s.content)
                subs.append(s)

        transcript = " ".join(total)
        subtitle = srt.compose(subs).upper()

        return (transcript, total_words, subtitle)


class VideoOverlay:
    """Handles video overlay operations including captions and images."""
    
    def __init__(self, transcript: List[Dict], images: List[Dict], video_path: str):
        """
        Initialize the overlay processor.
        
        Args:
            transcript: List of transcript entries with word, start, end
            images: List of image entries with entity, image_path
            video_path: Path to the input video file
        """
        self.transcript = transcript
        self.images = images
        self.video = VideoFileClip(video_path)
        self.video_path = video_path
        self.video_with_images = None
    
    @suppress_prints
    def write_subclip(self, video_path: str, clip_start: float, clip_end: float, output_path: str) -> None:
        """Extract a subclip from video using FFmpeg."""
        if (clip_end - clip_start) < 0.001:
            return
        command = shlex.split(
            f'ffmpeg -y -i {video_path} -ss {clip_start} -t {clip_end - clip_start} -c:v libx264 -c:a aac -strict experimental -y {output_path}'
        )
        subprocess.run(command)
    
    def convert_srt_to_ass(self, srt_file: str, ass_file: str) -> None:
        """Convert SRT subtitle file to ASS format."""
        subs = pysubs2.load(srt_file, encoding="utf-8")
        subs.save(ass_file)
    
    @suppress_prints
    def generate_overlay_transcript(self) -> List:
        """Generate text clips for transcript overlay."""
        text_clips = []
        for caption in self.transcript:
            text_clips.extend(self._create_text_clip(caption["word"], caption["start"], caption["end"]))
        return text_clips
    
    @suppress_prints
    def _create_text_clip(self, text: str, start_time: float, end_time: float) -> List:
        """Create a styled text clip with animation."""
        # Use default font if custom font not available
        custom_font_path = 'lemon_milk/LEMONMILK-Bold.otf'
        if not os.path.exists(custom_font_path):
            custom_font_path = None

        txt_clip = TextClip(
            text, 
            fontsize=60,
            font=custom_font_path, 
            color='#FCDD03',
            size=self.video.size, 
            method='caption',
            align="center"
        )

        shadow = TextClip(
            text, 
            fontsize=60,
            font=custom_font_path, 
            color='#000000',
            size=self.video.size, 
            method='caption',
            align="center"
        )

        pop_duration = 0.1

        def _pop_animation(t):
            if t < pop_duration:
                return 0.6 + 0.6 * (1 - (pop_duration - t) / pop_duration)
            else:
                return 1.0
            
        txt_clip = txt_clip.set_position((0, 0))
        shadow = shadow.set_position((3, 3))
        combined = CompositeVideoClip([shadow, txt_clip])
        combined = (combined
                    .set_start(start_time)
                    .set_end(end_time)
                    .set_position(("center", "center"))
                    .resize(lambda t: _pop_animation(t))
                    )
     
        return [combined]

    def sharpen(self) -> None:
        """Apply sharpening filter to video."""
        command = shlex.split(
            f'ffmpeg -i {self.video_path} -vf unsharp=3:3:1.5 sharpen.mp4'
        )
        subprocess.run(command)

    @suppress_prints
    def generate_overlay_images(self) -> None:
        """Generate image overlays with blur backgrounds."""
        image_timestamps = {}
        image_durations = {} 

        # Populate image timestamps
        for image in self.images:
            entity = image["entity"]
            image_timestamps[entity] = self._get_image_timestamp(entity)

        # Sort images based on appearance time
        self.images.sort(key=lambda x: image_timestamps[x["entity"]][0])
        
        # Calculate image durations
        for idx, image in enumerate(self.images):
            entity = image["entity"]
            p = 1.0
            if idx < (len(self.images) - 1): 
                next_entity = self.images[idx+1]["entity"]
                p = min(1.0, image_timestamps[next_entity][0]-image_timestamps[entity][0])
            image_durations[entity] = p 

        input_video_path = self.video_path
        image_clip_intervals = []

        for idx, image in enumerate(self.images):
            entity = image["entity"]
            image_path = image["image_path"]
            pan_duration = image_durations[entity]
            img_start, img_end = image_timestamps[entity]

            image_clip_intervals.append([f"subclip_{idx}.mp4", img_start, img_start+pan_duration])

            # Create image with blurred background
            command = shlex.split(
                f'ffmpeg -y -i {image_path} -lavfi \
                "[0:v]scale=1080*2:1920*2,boxblur=luma_radius=min(h\,w)/20:luma_power=1:chroma_radius=min(cw\,ch)/20:chroma_power=1[bg]; \
                [0:v]scale=1080:-1[ov];[bg][ov]overlay=(W-w)/2:(H-h)/2,crop=w=1080:h=1920" blurbg.png'
            )
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

            # Create image overlay transition
            command = shlex.split(f'ffmpeg -y -ss {img_start} -i {input_video_path} -loop 1 -t 2 -i blurbg.png \
               -filter_complex "[0:v]fps=fps=23.98,scale=1080:1920,settb=AVTB,split[v0a][v0b]; \
               [1:v]fps=fps=23.98,scale=1080:1920,settb=AVTB[scaled]; \
               [v0b]trim=start={pan_duration},setpts=PTS-STARTPTS,fps=fps=23.98[v0b_trimmed]; \
               [v0a][scaled]xfade=transition=smoothleft:duration=0.3,fps=fps=23.98[xfaded1]; \
               [xfaded1][v0b_trimmed]xfade=transition=smoothleft:duration=0.3:offset={pan_duration-0.3},format=yuv420p" \
               -t {pan_duration} subclip_{idx}.mp4'
            )
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

        # Create original video clips
        org_clip_intervals = []
        for i in range(len(image_clip_intervals)):
            clip_interval = []
            if i == (len(image_clip_intervals) - 1):
                clip_interval = [image_clip_intervals[i][2], self.video.duration]
                if (clip_interval[1] > clip_interval[0]):
                    org_clip_intervals.append([f"video_subclip_{i+1}.mp4", clip_interval[0], clip_interval[1]])
                    self.write_subclip(self.video_path, clip_interval[0], clip_interval[1], f"video_subclip_{i+1}.mp4")
            else:
                if i == 0:
                    clip_interval = [0, image_clip_intervals[i][1]]
                    if (clip_interval[1] > clip_interval[0]):
                        org_clip_intervals.append([f"video_subclip_{0}.mp4", clip_interval[0], clip_interval[1]])
                        self.write_subclip(self.video_path, clip_interval[0], clip_interval[1], f"video_subclip_{0}.mp4")
                
                clip_interval = [image_clip_intervals[i][2], image_clip_intervals[i+1][1]]
                if (clip_interval[1] > clip_interval[0]):
                    org_clip_intervals.append([f"video_subclip_{i+1}.mp4", clip_interval[0], clip_interval[1]])
                    self.write_subclip(self.video_path, clip_interval[0], clip_interval[1], f"video_subclip_{i+1}.mp4")

        image_clip_intervals.extend(org_clip_intervals)
        image_clip_intervals.sort(key=lambda x: x[1])

        # Concatenate all clips
        clip_video_files = [VideoFileClip(clip[0]) for clip in image_clip_intervals]
        concat_video_clips = concatenate_videoclips(clip_video_files, "compose", bg_color=None, padding=0)
        concat_video_clips.write_videofile("concat.mp4", codec="libx264", fps=self.video.fps, audio_codec="aac")
        self.video_with_images = VideoFileClip("concat.mp4")

        # Clean up temporary files
        for file in [img[0] for img in image_clip_intervals]:
            if os.path.exists(file):
                os.remove(file)
        
        for file in ["blurbg.png"]:
            if os.path.exists(file):
                os.remove(file)

        for image in self.images:
            file = image["image_path"]
            if os.path.exists(file):
                os.remove(file)
    
    @suppress_prints
    def _get_image_timestamp(self, entity: str) -> Tuple[float, float]:
        """Get timestamp for entity appearance in transcript."""
        occurrences = []
        for idx, caption in enumerate(self.transcript):
            word = caption["word"]
            if word == entity.split()[0]:
                n = len(entity.split())
                if idx + n < len(self.transcript):
                    occurrences.append([self.transcript[idx]["start"], self.transcript[idx+n]["end"]])
        return random.choice(occurrences) if occurrences else (0, 1)
    
    @suppress_prints
    def overlay_captions(self, text_clips: List) -> None:
        """Overlay text clips onto video."""
        final_video = CompositeVideoClip([self.video_with_images, *text_clips])
        final_video.write_videofile(f"videos/overlayed_final.mp4", codec="libx264", fps=self.video_with_images.fps, audio_codec="aac")
    
    @suppress_prints
    def ffmpeg_overlay_captions(self, transcript_path: str) -> None:
        """Overlay captions using FFmpeg with ASS subtitles."""
        self.convert_srt_to_ass(f'{transcript_path}/captions.srt', f'{transcript_path}/captions.ass')
        CaptionEffects.add_effects_to_ass_file(f'{transcript_path}/captions.ass',
                                "{\\move(192,144,192,140,0,50)\\fnFutura\\shad(1)\\1c&H00FFFF&\\an30\\fscx30\\fscy30\\t(0,100,0.5,\\fscx60\\fscy60)}")
        command = shlex.split(
            f'ffmpeg -y -i concat.mp4 -vf "subtitles={transcript_path}/captions.ass:force_style=\'Spacing=0.8,BorderStyle=1,Outline=0,Bold=-1\'" overlayed_final.mp4'
            )
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


class VideoCaptioner:
    """Main class that orchestrates the entire captioning process."""
    
    def __init__(self, video_path: str, model_path: str = "vosk-model-en-us-0.42-gigaspeech"):
        """
        Initialize the video captioner.
        
        Args:
            video_path: Path to the input video file
            model_path: Path to the Vosk model directory
        """
        self.video_path = video_path
        self.model_path = model_path
        self.transcriber = VideoTranscriber(video_path, model_path)
        self.overlay = None
    
    def transcribe_video(self) -> str:
        """
        Transcribe the video and generate subtitle files.
        
        Returns:
            Path to the folder containing generated files
        """
        return self.transcriber.extract_transcript()
    
    def add_captions_to_video(self, transcript_folder: str, images: List[Dict] = None, 
                            output_path: str = "output_with_captions.mp4", 
                            use_ffmpeg: bool = True) -> str:
        """
        Add captions to the video.
        
        Args:
            transcript_folder: Path to folder containing transcript files
            images: List of image overlays (optional)
            output_path: Path for output video
            use_ffmpeg: Whether to use FFmpeg for caption overlay (faster)
            
        Returns:
            Path to the output video file
        """
        # Load transcript data
        words_file = os.path.join(transcript_folder, "words.json")
        with open(words_file, "r") as f:
            transcript_data = json.load(f)
        
        # Initialize overlay processor
        self.overlay = VideoOverlay(transcript_data, images or [], self.video_path)
        
        if use_ffmpeg:
            # Use FFmpeg for faster processing
            self.overlay.ffmpeg_overlay_captions(transcript_folder)
            return "overlayed_final.mp4"
        else:
            # Use MoviePy for more control
            if images:
                self.overlay.generate_overlay_images()
            text_clips = self.overlay.generate_overlay_transcript()
            self.overlay.overlay_captions(text_clips)
            return "videos/overlayed_final.mp4"
    
    def process_video(self, images: List[Dict] = None, output_path: str = "output_with_captions.mp4") -> str:
        """
        Complete video processing pipeline.
        
        Args:
            images: List of image overlays (optional)
            output_path: Path for output video
            
        Returns:
            Path to the output video file
        """
        print("Starting video transcription...")
        transcript_folder = self.transcribe_video()
        print(f"Transcription complete. Files saved to: {transcript_folder}")
        
        print("Adding captions to video...")
        output_file = self.add_captions_to_video(transcript_folder, images, output_path)
        print(f"Video processing complete. Output saved to: {output_file}")
        
        return output_file


def main():
    """Command-line interface for the video captioner."""
    parser = argparse.ArgumentParser(description="Video Captioner - Add captions to videos")
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument("-o", "--output", default="output_with_captions.mp4", help="Output video path")
    parser.add_argument("-m", "--model", default="vosk-model-en-us-0.42-gigaspeech", help="Vosk model path")
    parser.add_argument("--ffmpeg", action="store_true", help="Use FFmpeg for caption overlay (faster)")
    parser.add_argument("--transcribe-only", action="store_true", help="Only transcribe, don't add captions")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video_path):
        print(f"Error: Video file '{args.video_path}' not found.")
        sys.exit(1)
    
    captioner = VideoCaptioner(args.video_path, args.model)
    
    if args.transcribe_only:
        transcript_folder = captioner.transcribe_video()
        print(f"Transcription complete. Files saved to: {transcript_folder}")
    else:
        captioner.process_video(output_path=args.output)


if __name__ == "__main__":
    main()
