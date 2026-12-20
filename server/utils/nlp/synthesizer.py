import torch

from omnivoice import OmniVoice

from env import EnvService, EnvVars
from utils.logger import Logger, LogLevel
from services.audio import AudioService

AUDIO_SAMPLE_RATE = EnvService.get_int(EnvVars.AUDIO_SAMPLE_RATE.value)
TTS_DEVICE_MAP = EnvService.get(EnvVars.TTS_DEVICE_MAP.value)

class Synthesizer:
    def __init__(self):
        self.tts_model = None
        self.init_tts_model()

    def text_to_speech(self, transcript):
        audio_raw = self.tts_model.generate(transcript)
        return AudioService.generate_audio(audio_raw)

    def init_tts_model(self):
        try:
            Logger.log(LogLevel.SYNTHESIZER, "Loading TTS model...")
            # TODO: Load pretrained voice data like we do training data for Agent
            self.tts_model = OmniVoice.from_pretrained(
                "k2-fsa/OmniVoice",
                device_map=TTS_DEVICE_MAP,
                dtype=torch.float16
            )
            Logger.log(
                LogLevel.SYNTHESIZER, "TTS model loaded successfully."
            )
        except Exception as e:
            Logger.log(LogLevel.ERROR, f"TTS model failed to initialize, {e}")
            raise ValueError("TTS model failed to initialize.")
