import numpy as np
import threading
import time
from config import Config
import logging

logger = logging.getLogger(__name__)

class Translator:
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.model = None
        self.tokenizer = None
        self.is_initialized = False
        self.cache = {}
        self.cache_order = []
        self.use_argos = False
        
    def initialize(self, use_argos: bool = False):
        if self.is_initialized:
            return
            
        self.use_argos = use_argos
        
        if use_argos:
            self._initialize_argos()
        else:
            self._initialize_huggingface()
            
    def _initialize_argos(self):
        try:
            import argostranslate.package
            import argostranslate.translate
            
            logger.info("Initializing Argos Translate...")
            
            from_code = "zh"
            to_code = "en"
            
            argostranslate.package.update_package_index()
            available_packages = argostranslate.package.get_available_packages()
            package_to_install = next(
                filter(
                    lambda x: x.from_code == from_code and x.to_code == to_code,
                    available_packages
                ),
                None
            )
            
            if package_to_install:
                argostranslate.package.install_from_path(package_to_install.download())
                logger.info("Argos Translate model downloaded and installed")
            else:
                logger.warning("Argos Translate zh-en model not found, trying to use existing models")
                
            self.model = argostranslate.translate
            self.is_initialized = True
            logger.info("Argos Translate initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Argos Translate: {e}")
            logger.info("Falling back to HuggingFace model...")
            self._initialize_huggingface()
            
    def _initialize_huggingface(self):
        try:
            from transformers import MarianMTModel, MarianTokenizer
            
            model_name = self.config.TRANSLATION_MODEL
            logger.info(f"Loading translation model: {model_name}")
            
            self.tokenizer = MarianTokenizer.from_pretrained(model_name)
            self.model = MarianMTModel.from_pretrained(model_name)
            
            self.is_initialized = True
            logger.info("Translation model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load translation model: {e}")
            raise
            
    def translate(self, text: str, source_lang: str = "zh", target_lang: str = "en") -> str:
        if not self.is_initialized:
            self.initialize()
            
        if not text or not text.strip():
            return ""
            
        try:
            cache_key = None
            if self.config.ENABLE_CACHE:
                cache_key = f"{text}_{source_lang}_{target_lang}"
                if cache_key in self.cache:
                    return self.cache[cache_key]
            
            if self.use_argos:
                translated = self.model.translate(text, source_lang, target_lang)
            else:
                translated = self._translate_huggingface(text, source_lang, target_lang)
                
            if self.config.ENABLE_CACHE and cache_key:
                self._add_to_cache(cache_key, translated)
                
            return translated
            
        except Exception as e:
            logger.error(f"Translation error: {e}")
            return text
            
    def _translate_huggingface(self, text: str, source_lang: str, target_lang: str) -> str:
        if source_lang != "zh" or target_lang != "en":
            logger.warning(f"Unsupported language pair: {source_lang} -> {target_lang}")
            return text
            
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        outputs = self.model.generate(
            **inputs,
            max_length=512,
            num_beams=4,
            early_stopping=True
        )
        
        translated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return translated
        
    def translate_batch(self, texts: list, source_lang: str = "zh", target_lang: str = "en") -> list:
        if not self.is_initialized:
            self.initialize()
            
        results = []
        for text in texts:
            translated = self.translate(text, source_lang, target_lang)
            results.append(translated)
            
        return results
        
    def _add_to_cache(self, key: str, value: str):
        if len(self.cache) >= self.config.CACHE_SIZE:
            oldest_key = self.cache_order.pop(0)
            del self.cache[oldest_key]
            
        self.cache[key] = value
        self.cache_order.append(key)
        
    def clear_cache(self):
        self.cache.clear()
        self.cache_order.clear()
        logger.info("Translation cache cleared")
        
    def __enter__(self):
        self.initialize()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass
