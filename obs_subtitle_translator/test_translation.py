import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from translator import Translator
from speech_recognizer import SpeechRecognizer
from config import Config

def test_translation():
    print("=" * 60)
    print("Testing Translation Module")
    print("=" * 60)
    
    config = Config()
    translator = Translator(config)
    
    print("\nInitializing translator (using Helsinki-NLP model)...")
    translator.initialize(use_argos=False)
    
    test_sentences = [
        "你好，世界！",
        "这是一个测试句子。",
        "欢迎使用实时字幕翻译系统。",
        "人工智能正在改变我们的生活。",
        "今天天气真不错。"
    ]
    
    print("\nTesting translation:")
    print("-" * 60)
    
    for sentence in test_sentences:
        result = translator.translate(sentence, source_lang="zh", target_lang="en")
        print(f"中文: {sentence}")
        print(f"英文: {result}")
        print("-" * 60)
    
    print("\nTranslation test completed!")
    return True

def test_speech_recognizer():
    print("\n" + "=" * 60)
    print("Testing Speech Recognizer Module")
    print("=" * 60)
    
    try:
        import numpy as np
        
        config = Config()
        recognizer = SpeechRecognizer(config)
        
        print("\nInitializing speech recognizer...")
        recognizer.initialize()
        
        sample_rate = 16000
        duration = 2
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        test_audio = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        
        print("\nSpeech recognizer initialized successfully!")
        print("Note: Real speech recognition requires actual audio input.")
        
        return True
        
    except Exception as e:
        print(f"Error initializing speech recognizer: {e}")
        return False

def main():
    print("=" * 60)
    print("OBS Subtitle Translator - Test Suite")
    print("=" * 60)
    
    tests_passed = 0
    tests_total = 0
    
    tests_total += 1
    if test_translation():
        tests_passed += 1
    
    tests_total += 1
    if test_speech_recognizer():
        tests_passed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Results: {tests_passed}/{tests_total} passed")
    print("=" * 60)
    
    if tests_passed == tests_total:
        print("\nAll tests passed! You can now run the main program.")
        print("Usage: python main.py")
        print("       python main.py --port 5000")
        print("       python main.py --argos (to use Argos Translate)")
    else:
        print("\nSome tests failed. Please check the errors above.")

if __name__ == "__main__":
    main()
