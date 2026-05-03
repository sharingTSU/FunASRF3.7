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
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                ncpu=4,
            )
            
            self.is_initialized = True
            logger.info("FunASR model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load FunASR model: {e}")
            raise
            
    def _extract_text(self, result_item) -> str:
        if isinstance(result_item, dict):
            if "text" in result_item:
                return result_item["text"]
            elif "pre_text" in result_item:
                return result_item["pre_text"]
            elif "value" in result_item:
                return result_item["value"]
            else:
                for key in result_item:
                    if isinstance(result_item[key], str) and len(result_item[key]) > 0:
                        return result_item[key]
        elif isinstance(result_item, str):
            return result_item
        return ""
        
    def _postprocess_text(self, text: str) -> str:
        if not text:
            return ""
            
        try:
            from funasr.utils.postprocess_utils import rich_transcription_postprocess
            return rich_transcription_postprocess(text)
        except ImportError:
            for tag in ["<|zh|>", "<|en|>", "<|yue|>", "<|ja|>", "<|ko|>", "<|nospeech|>"]:
                text = text.replace(tag, "")
            for tag in ["<|NEUTRAL|>", "<|HAPPY|>", "<|SAD|>", "<|ANGRY|>", "<|FEARFUL|>", "<|DISGUSTED|>", "<|SURPRISED|>"]:
                text = text.replace(tag, "")
            for tag in ["<|BGM|>", "<|Speech|>", "<|Applause|>", "<|Laughter|>"]:
                text = text.replace(tag, "")
            return text.strip()
            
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
                language=language,
                use_itn=True,
                batch_size_s=60,
                merge_vad=True,
                merge_length_s=15,
            )
            
            logger.info(f"Raw recognition result: {result}")
            
            text = ""
            if result and len(result) > 0:
                raw_text = self._extract_text(result[0])
                text = self._postprocess_text(raw_text)
                logger.info(f"Processed text: {text}")
                
            if self.config.ENABLE_CACHE and cache_key:
                self._add_to_cache(cache_key, text)
                
            return text
            
        except Exception as e:
            logger.error(f"Recognition error: {e}", exc_info=True)
            return ""
            
    def recognize_streaming(self, audio_generator, language: str = "zh"):
        if not self.is_initialized:
            self.initialize()
            
        for audio_chunk in audio_generator:
            try:
                audio_float = audio_chunk.astype(np.float32) / 32768.0
                
                result = self.model.generate(
                    input=audio_float,
                    language=language,
                    use_itn=True,
                )
                
                if result and len(result) > 0:
                    raw_text = self._extract_text(result[0])
                    text = self._postprocess_text(raw_text)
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
