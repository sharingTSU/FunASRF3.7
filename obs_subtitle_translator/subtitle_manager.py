import time
import threading
from collections import deque
from config import Config
import logging

logger = logging.getLogger(__name__)

class Subtitle:
    def __init__(self, chinese_text: str, english_text: str, timestamp: float = None):
        self.chinese_text = chinese_text
        self.english_text = english_text
        self.timestamp = timestamp or time.time()
        self.id = hash(f"{chinese_text}_{english_text}_{self.timestamp}")
        
    def to_dict(self):
        return {
            "id": self.id,
            "chinese": self.chinese_text,
            "english": self.english_text,
            "timestamp": self.timestamp
        }

class SubtitleManager:
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.current_subtitle = None
        self.subtitle_history = deque(maxlen=50)
        self.subtitle_callbacks = []
        self.lock = threading.Lock()
        self.display_timer = None
        
    def add_subtitle(self, chinese_text: str, english_text: str) -> Subtitle:
        with self.lock:
            subtitle = Subtitle(chinese_text, english_text)
            self.current_subtitle = subtitle
            self.subtitle_history.append(subtitle)
            
            self._notify_callbacks(subtitle)
            self._start_display_timer()
            
            logger.info(f"New subtitle: {chinese_text} -> {english_text}")
            return subtitle
            
    def _start_display_timer(self):
        if self.display_timer is not None:
            self.display_timer.cancel()
            
        self.display_timer = threading.Timer(
            self.config.SUBTITLE_DISPLAY_DURATION,
            self._clear_current_subtitle
        )
        self.display_timer.start()
        
    def _clear_current_subtitle(self):
        with self.lock:
            self.current_subtitle = None
            self._notify_callbacks(None)
            
    def get_current_subtitle(self) -> Subtitle:
        with self.lock:
            return self.current_subtitle
            
    def get_recent_subtitles(self, count: int = 10) -> list:
        with self.lock:
            recent = list(self.subtitle_history)[-count:]
            return [s.to_dict() for s in recent]
            
    def register_callback(self, callback):
        self.subtitle_callbacks.append(callback)
        
    def unregister_callback(self, callback):
        if callback in self.subtitle_callbacks:
            self.subtitle_callbacks.remove(callback)
            
    def _notify_callbacks(self, subtitle: Subtitle):
        for callback in self.subtitle_callbacks:
            try:
                if subtitle:
                    callback(subtitle.to_dict())
                else:
                    callback(None)
            except Exception as e:
                logger.error(f"Callback error: {e}")
                
    def clear_all(self):
        with self.lock:
            if self.display_timer is not None:
                self.display_timer.cancel()
                self.display_timer = None
                
            self.current_subtitle = None
            self.subtitle_history.clear()
            self._notify_callbacks(None)
            
        logger.info("All subtitles cleared")
