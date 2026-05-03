import os

class Config:
    # 音频配置
    AUDIO_SAMPLE_RATE = 16000
    AUDIO_CHANNELS = 1
    AUDIO_FORMAT = 2
    AUDIO_CHUNK = 1024
    
    # FunASR 模型配置
    FUNASR_MODEL = "iic/SenseVoiceSmall"
    FUNASR_VAD_MODEL = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
    FUNASR_PUNC_MODEL = "iic/punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727"
    
    # 翻译配置
    TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-zh-en"
    
    # 服务器配置
    SERVER_HOST = "127.0.0.1"
    SERVER_PORT = 5000
    
    # 字幕配置
    MAX_CHINESE_CHARS = 30
    MAX_ENGLISH_WORDS = 50
    SUBTITLE_DISPLAY_DURATION = 5.0
    SUBTITLE_FADE_DURATION = 0.5
    
    # 缓存配置
    CACHE_SIZE = 100
    ENABLE_CACHE = True
    
    # 调试模式
    DEBUG = False
    LOG_LEVEL = "INFO"
