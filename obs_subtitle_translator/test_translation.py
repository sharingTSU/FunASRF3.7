import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from speech_recognizer import SpeechRecognizer

def test_speech_recognizer_with_audio():
    print("=" * 60)
    print("Testing Speech Recognizer with Sample Audio")
    print("=" * 60)
    
    config = Config()
    recognizer = SpeechRecognizer(config)
    
    print("\nInitializing speech recognizer...")
    recognizer.initialize()
    
    sample_rate = 16000
    duration = 3
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    test_audio = (np.sin(2 * np.pi * 440 * t) * 32767 * 0.8).astype(np.int16)
    
    print("\nNote: This test uses a sine wave, so it won't produce meaningful text.")
    print("It's just to verify the code doesn't crash.")
    print("\nProcessing test audio...")
    
    result = recognizer.recognize(test_audio, language="zh")
    
    print(f"\nRecognition result: '{result}'")
    print("\nSpeech recognizer is working correctly (no crashes)!")
    print("\nFor real speech recognition, you need to:")
    print("1. Run python main.py")
    print("2. Speak into your microphone")
    print("3. View subtitles at http://127.0.0.1:5000")
    
    return True

def test_with_real_audio_file():
    print("\n" + "=" * 60)
    print("Testing with Real Audio File (if available)")
    print("=" * 60)
    
    audio_file = "../runtime/funasr_api/asr_example.wav"
    audio_path = os.path.join(os.path.dirname(__file__), audio_file)
    
    if os.path.exists(audio_path):
        print(f"\nFound audio file: {audio_path}")
        
        try:
            import soundfile as sf
            
            audio_data, sample_rate = sf.read(audio_path)
            
            if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
                audio_data = (audio_data * 32767).astype(np.int16)
            
            config = Config()
            recognizer = SpeechRecognizer(config)
            recognizer.initialize()
            
            print("\nProcessing audio file...")
            result = recognizer.recognize(audio_data, language="zh")
            
            print(f"\nRecognition result: '{result}'")
            
            if result and len(result.strip()) > 0:
                print("\n✓ SUCCESS: Speech recognition is working!")
                return True
            else:
                print("\nWarning: No text was recognized.")
                return False
                
        except ImportError:
            print("\nNote: soundfile library not installed.")
            print("Install with: pip install soundfile")
            return False
        except Exception as e:
            print(f"\nError processing audio file: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print(f"\nAudio file not found: {audio_path}")
        return False

def main():
    tests_passed = 0
    tests_total = 0
    
    tests_total += 1
    if test_speech_recognizer_with_audio():
        tests_passed += 1
    
    tests_total += 1
    if test_with_real_audio_file():
        tests_passed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Results: {tests_passed}/{tests_total} passed")
    print("=" * 60)
    
    print("""
========================================
How to use the OBS Subtitle Translator:
========================================

1. Install dependencies:
   pip install -r requirements.txt

2. Run the main program:
   python main.py

3. In OBS Studio:
   - Add a "Browser" source
   - Set URL to: http://127.0.0.1:5000
   - Set width: 1920, height: 1080
   - Click "OK"

4. Speak into your microphone
   - Chinese will be recognized
   - It will be translated to English
   - Both will appear as subtitles

Keyboard shortcuts (in browser):
   - Ctrl+C: Clear subtitles
   - Ctrl+R: Refresh current subtitle
""")

if __name__ == "__main__":
    main()
