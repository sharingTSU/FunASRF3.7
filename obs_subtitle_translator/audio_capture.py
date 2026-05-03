import pyaudio
import numpy as np
import threading
import time
from queue import Queue
from config import Config
import logging

logger = logging.getLogger(__name__)

class AudioCapture:
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.p = None
        self.stream = None
        self.is_running = False
        self.audio_queue = Queue(maxsize=100)
        self.thread = None
        
    def start(self):
        if self.is_running:
            logger.warning("Audio capture is already running")
            return
            
        self.p = pyaudio.PyAudio()
        
        try:
            self.stream = self.p.open(
                format=self.config.AUDIO_FORMAT,
                channels=self.config.AUDIO_CHANNELS,
                rate=self.config.AUDIO_SAMPLE_RATE,
                input=True,
                frames_per_buffer=self.config.AUDIO_CHUNK,
                stream_callback=self._audio_callback
            )
            
            self.is_running = True
            self.stream.start_stream()
            logger.info("Audio capture started successfully")
            
        except Exception as e:
            logger.error(f"Failed to start audio capture: {e}")
            self.stop()
            raise
            
    def _audio_callback(self, in_data, frame_count, time_info, status):
        if status:
            logger.warning(f"Audio callback status: {status}")
            
        try:
            audio_data = np.frombuffer(in_data, dtype=np.int16)
            self.audio_queue.put(audio_data, block=False)
        except:
            pass
            
        return (in_data, pyaudio.paContinue)
        
    def get_audio_chunk(self, timeout=0.1):
        try:
            return self.audio_queue.get(timeout=timeout)
        except:
            return None
            
    def get_audio_chunks(self, num_chunks=10):
        chunks = []
        for _ in range(num_chunks):
            chunk = self.get_audio_chunk()
            if chunk is not None:
                chunks.append(chunk)
        return chunks
        
    def stop(self):
        self.is_running = False
        
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
            self.stream = None
            
        if self.p is not None:
            try:
                self.p.terminate()
            except:
                pass
            self.p = None
            
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except:
                pass
                
        logger.info("Audio capture stopped")
        
    def __enter__(self):
        self.start()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
