import os

from dotenv import load_dotenv
from enum import Enum

load_dotenv()


class EnvVars(Enum):
    AUDIO_SAMPLE_RATE = "AUDIO_SAMPLE_RATE"
    DEBUG = "DEBUG"
    AGENT_DEVICE_MAP = "AGENT_DEVICE_MAP"
    MAX_NEW_TOKENS = "MAX_NEW_TOKENS"
    SELECTED_PRETRAINED_MODEL = "SELECTED_PRETRAINED_MODEL"
    PRETRAINED_MODEL_DIR = "PRETRAINED_MODEL_DIR"
    ROUTE_ASR = "ROUTE_ASR"
    ROUTE_TTS = "ROUTE_TTS"
    ROUTE_INIT_AGENT = "ROUTE_INIT_AGENT"
    ROUTE_INIT_TRAINING = "ROUTE_INIT_TRAINING"
    SERVER_PORT = "SERVER_PORT"
    SERVER_HOST = "SERVER_HOST"
    PROMPT_STARTUP = "PROMPT_STARTUP"
    PROMPT_TRANSCRIPTION = "PROMPT_TRANSCRIPTION"
    TRAINING_ARGS_NUM_EPOCHS = "TRAINING_ARGS_NUM_EPOCHS"
    TRAINER_MODEL = "TRAINER_MODEL"
    TTS_DEVICE_MAP = "TTS_DEVICE_MAP"


_DEBUG = os.getenv(EnvVars.DEBUG.value, "false").strip()
DEBUG = _DEBUG.lower() == "true" if _DEBUG else False


class EnvService:
    @staticmethod
    def get(key: str, default: str = None) -> str:
        assert EnvVars(key) is not None, f"Invalid environment variable key: {key}"

        value = os.getenv(key)
        if value is None or value == "":
            if default is not None:
                os.environ[key] = default
                return default
            raise ValueError(f"Environment variable '{key}' not set.")
        else:
            value = value.strip()
            return value

    @staticmethod
    def get_int(key: str, default: int = None) -> int:
        assert EnvVars(key) is not None, f"Invalid environment variable key: {key}"

        value = os.getenv(key)
        if value is None or value == "":
            if default is not None:
                os.environ[key] = str(default)
                return default
            raise ValueError(f"Environment variable '{key}' not set.")
        else:
            value = value.strip()
            return int(value)

    @staticmethod
    def is_debug() -> bool:
        return DEBUG
