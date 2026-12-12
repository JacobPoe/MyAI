import base64
import io
import scipy
import torch

from omnivoice import OmniVoice

from env import EnvService, EnvVars
from utils.logger import Logger, LogLevel

AUDIO_SAMPLE_RATE = EnvService.get_int(EnvVars.AUDIO_SAMPLE_RATE.value)
TTS_DEVICE_MAP = EnvService.get(EnvVars.TTS_DEVICE_MAP.value)

class Synthesizer:
    def __init__(self):
        self.tts_model = None
        self.init_tts_model()

    def generate_audio(self, transcript):
        Logger.log(LogLevel.SYNTHESIZER, f"Generating audio response...")
        audio_raw = self.tts_model.generate(transcript)

        # Store audio data to a buffer
        audio_buffer = io.BytesIO()
        scipy.io.wavfile.write(
            audio_buffer, rate=AUDIO_SAMPLE_RATE, data=audio_raw[0]
        )
        audio_buffer.seek(0)
        Logger.log(LogLevel.SYNTHESIZER, f"Audio response generated.")

        # Encode the audio buffer to base64
        return base64.b64encode(audio_buffer.read()).decode("utf-8")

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
