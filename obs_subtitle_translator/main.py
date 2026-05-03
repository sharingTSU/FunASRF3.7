import numpy as np
import threading
import time
import logging
import sys
import signal
from typing import Optional

from config import Config
from audio_capture import AudioCapture
from speech_recognizer import SpeechRecognizer
from translator import Translator
from subtitle_manager import SubtitleManager
from web_server import WebServer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

class OBSSubtitleTranslator:
    def __init__(self, config: Config = None):
        self.config = config or Config()
        
        self.audio_capture: Optional[AudioCapture] = None
        self.speech_recognizer: Optional[SpeechRecognizer] = None
        self.translator: Optional[Translator] = None
        self.subtitle_manager: Optional[SubtitleManager] = None
        self.web_server: Optional[WebServer] = None
        
        self.is_running = False
        self.main_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        
        self.audio_buffer = []
        self.buffer_lock = threading.Lock()
        self.last_recognition_time = 0
        self.silence_duration = 0
        
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
    def initialize(self, use_argos_translate: bool = False):
        logger.info("Initializing OBS Subtitle Translator...")
        
        self.subtitle_manager = SubtitleManager(self.config)
        self.web_server = WebServer(self.subtitle_manager, self.config)
        
        self.speech_recognizer = SpeechRecognizer(self.config)
        self.speech_recognizer.initialize()
        
        self.translator = Translator(self.config)
        self.translator.initialize(use_argos=use_argos_translate)
        
        self.audio_capture = AudioCapture(self.config)
        
        logger.info("All components initialized successfully")
        
    def start(self):
        if self.is_running:
            logger.warning("System is already running")
            return
            
        logger.info("Starting OBS Subtitle Translator...")
        
        self.web_server.start()
        self.audio_capture.start()
        
        self.is_running = True
        self.stop_event.clear()
        
        self.main_thread = threading.Thread(target=self._main_loop, daemon=True)
        self.main_thread.start()
        
        logger.info("System started successfully")
        logger.info(f"Web server running at http://{self.config.SERVER_HOST}:{self.config.SERVER_PORT}")
        logger.info("Press Ctrl+C to stop")
        
    def _main_loop(self):
        chunk_duration = self.config.AUDIO_CHUNK / self.config.AUDIO_SAMPLE_RATE
        min_recognition_interval = 1.0
        silence_threshold = 2.0
        
        while not self.stop_event.is_set():
            try:
                audio_chunk = self.audio_capture.get_audio_chunk(timeout=0.1)
                
                if audio_chunk is not None:
                    with self.buffer_lock:
                        self.audio_buffer.append(audio_chunk)
                        self.silence_duration = 0
                    
                    current_time = time.time()
                    buffer_duration = len(self.audio_buffer) * chunk_duration
                    
                    if (current_time - self.last_recognition_time >= min_recognition_interval and 
                        buffer_duration >= 0.5):
                        self._process_audio_buffer()
                else:
                    with self.buffer_lock:
                        if len(self.audio_buffer) > 0:
                            self.silence_duration += 0.1
                            if self.silence_duration >= silence_threshold:
                                self._process_audio_buffer()
                                
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                
    def _process_audio_buffer(self):
        with self.buffer_lock:
            if len(self.audio_buffer) == 0:
                return
                
            combined_audio = np.concatenate(self.audio_buffer)
            self.audio_buffer = []
            self.silence_duration = 0
            
        self.last_recognition_time = time.time()
        
        try:
            chinese_text = self.speech_recognizer.recognize(combined_audio, language="zh")
            
            if chinese_text and chinese_text.strip():
                logger.info(f"Recognized: {chinese_text}")
                
                english_text = self.translator.translate(chinese_text, source_lang="zh", target_lang="en")
                
                logger.info(f"Translated: {english_text}")
                
                self.subtitle_manager.add_subtitle(chinese_text, english_text)
                
        except Exception as e:
            logger.error(f"Processing error: {e}")
            
    def stop(self):
        if not self.is_running:
            return
            
        logger.info("Stopping OBS Subtitle Translator...")
        
        self.stop_event.set()
        
        if self.main_thread is not None:
            self.main_thread.join(timeout=5.0)
            
        if self.audio_capture is not None:
            self.audio_capture.stop()
            
        if self.web_server is not None:
            self.web_server.stop()
            
        if self.subtitle_manager is not None:
            self.subtitle_manager.clear_all()
            
        self.is_running = False
        logger.info("System stopped")
        
    def _signal_handler(self, signum, frame):
        logger.info(f"Received signal {signum}")
        self.stop()
        sys.exit(0)
        
    def __enter__(self):
        self.initialize()
        self.start()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='OBS Real-time Subtitle Translator')
    parser.add_argument('--argos', action='store_true', help='Use Argos Translate instead of Helsinki-NLP')
    parser.add_argument('--port', type=int, default=5000, help='Web server port (default: 5000)')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Web server host (default: 127.0.0.1)')
    
    args = parser.parse_args()
    
    config = Config()
    config.SERVER_PORT = args.port
    config.SERVER_HOST = args.host
    
    translator = OBSSubtitleTranslator(config)
    
    try:
        translator.initialize(use_argos_translate=args.argos)
        translator.start()
        
        while translator.is_running:
            time.sleep(1.0)
            
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    finally:
        translator.stop()

if __name__ == "__main__":
    main()
