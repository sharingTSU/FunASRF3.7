import numpy as np
import threading
import time
from queue import Queue
from config import Config
import logging

logger = logging.getLogger(__name__)

class SpeechRecognizer:
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.model = None
        self.is_initialized = False
        self.cache = {}
        self.cache_order = []
        
    def initialize(self):
        if self.is_initialized:
            return
            
        try:
            from funasr import AutoModel
            
            logger.info(f"Loading FunASR model: {self.config.FUNASR_MODEL}")
            
            self.model = AutoModel(
                model=self.config.FUNASR_MODEL,
                vad_model=self.config.FUNASR_VAD_MODEL,
                punc_model=self.config.FUNASR_PUNC_MODEL,
                spk_model=None,
                ncpu=4,
            )
            
            self.is_initialized = True
            logger.info("FunASR model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load FunASR model: {e}")
            raise
            
    def recognize(self, audio_data: np.ndarray, language: str = "zh") -> str:
        if not self.is_initialized:
            self.initialize()
            
        try:
            audio_float = audio_data.astype(np.float32) / 32768.0
            
            cache_key = None
            if self.config.ENABLE_CACHE:
                cache_key = f"{hash(audio_float.tobytes())}_{language}"
                if cache_key in self.cache:
                    return self.cache[cache_key]
            
            result = self.model.generate(
                input=audio_float,
                cache={},
                language=language,
                use_itn=True,
                batch_size_s=60,
            )
            
            text = ""
            if result and len(result) > 0:
                text = result[0].get("text", "")
                
            if self.config.ENABLE_CACHE and cache_key:
                self._add_to_cache(cache_key, text)
                
            return text
            
        except Exception as e:
            logger.error(f"Recognition error: {e}")
            return ""
            
    def recognize_streaming(self, audio_generator, language: str = "zh"):
        if not self.is_initialized:
            self.initialize()
            
        chunk_size = [0, 10, 5]
        chunk_stride = chunk_size[1] * 960
        cache = {}
        
        for audio_chunk in audio_generator:
            try:
                audio_float = audio_chunk.astype(np.float32) / 32768.0
                
                result = self.model.generate(
                    input=audio_float,
                    cache=cache,
                    is_final=False,
                    chunk_size=chunk_size,
                    language=language,
                )
                
                if result and len(result) > 0:
                    text = result[0].get("text", "")
                    if text:
                        yield text
                        
            except Exception as e:
                logger.error(f"Streaming recognition error: {e}")
                continue
                
    def _add_to_cache(self, key: str, value: str):
        if len(self.cache) >= self.config.CACHE_SIZE:
            oldest_key = self.cache_order.pop(0)
            del self.cache[oldest_key]
            
        self.cache[key] = value
        self.cache_order.append(key)
        
    def clear_cache(self):
        self.cache.clear()
        self.cache_order.clear()
        logger.info("Cache cleared")
        
    def __enter__(self):
        self.initialize()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass
