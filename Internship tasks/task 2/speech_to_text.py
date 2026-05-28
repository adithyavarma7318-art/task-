#!/usr/bin/env python3
"""
CODETECH SOLUTION - SEMESTER VACATION INTERNSHIP
Speech-to-Text Transcription Tool
Author: [Your Name]
Description: Extractive STT system using SpeechRecognition + Google Web Speech API.
"""

import speech_recognition as sr
import os
import sys

class SpeechToTextConverter:
    """Converts short audio clips to text using pre-trained speech recognition APIs."""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        
    def transcribe_file(self, audio_path: str, language: str = "en-IN") -> str:
        """
        Transcribe a local audio file to text.
        :param audio_path: Path to .wav audio file
        :param language: Language code (default: Indian English)
        :return: Transcribed text or error message
        """
        if not os.path.exists(audio_path):
            return f"❌ File not found: {audio_path}"
            
        if not audio_path.lower().endswith(".wav"):
            return "⚠️  Please provide a .wav file for best compatibility."

        try:
            with sr.AudioFile(audio_path) as source:
                print(f"🎧 Loading & processing: {os.path.basename(audio_path)}...")
                audio_data = self.recognizer.record(source)  # Read entire file
                
            print("🌐 Sending to speech recognition engine...")
            # Google Web Speech API (free, no API key for limited usage)
            text = self.recognizer.recognize_google(audio_data, language=language)
            return text
            
        except sr.UnknownValueError:
            return "❌ Could not understand audio. Ensure clear speech & low background noise."
        except sr.RequestError as e:
            return f"❌ API/Network error: {e}\n💡 Check internet connection or try offline model later."
        except Exception as e:
            return f"❌ Unexpected error: {e}"


def main():
    print("=" * 60)
    print("       CODETECH SOLUTION: SPEECH-TO-TEXT SYSTEM")
    print("=" * 60)
    
    # 📂 Default audio file path
    AUDIO_FILE = "sample_clip.wav"
    
    if not os.path.exists(AUDIO_FILE):
        print(f"\n⚠️  '{AUDIO_FILE}' not found in the current directory.")
        print("\n📌 HOW TO CREATE A TEST AUDIO FILE:")
        print("   1. Use your phone/PC voice recorder")
        print("   2. Save as .wav format")
        print("   3. Place it in the same folder as this script")
        print("   4. Update AUDIO_FILE variable above")
        print("\n💡 Alternatively, download a sample: https://www2.cs.uic.edu/~i101/SoundFiles/")
        sys.exit(1)

    # Initialize & run
    stt = SpeechToTextConverter()
    transcription = stt.transcribe_file(AUDIO_FILE)
    
    print("\n" + "-" * 60)
    print("📝 TRANSCRIPTION RESULT:")
    print("-" * 60)
    print(transcription)
    print("=" * 60)
    print("✅ Transcription complete. Ready for CodeTech internship submission.\n")


if __name__ == "__main__":
    main()