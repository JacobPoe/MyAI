import os

from dotenv import load_dotenv
from enum import Enum

load_dotenv()


class EnvVars(Enum):
    AUDIO_SAMPLE_RATE = "AUDIO_SAMPLE_RATE"
    DEBUG = "DEBUG"
    PRETRAINED_MODEL_DIR = "PRETRAINED_MODEL_DIR"

    SERVER_HOST = "SERVER_HOST"
    SERVER_PORT = "SERVER_PORT"
    ROUTE_ASR = "ROUTE_ASR"
    ROUTE_TTS = "ROUTE_TTS"
    ROUTE_INIT_AGENT = "ROUTE_INIT_AGENT"
    ROUTE_INIT_TRAINING = "ROUTE_INIT_TRAINING"

    AGENT_DEVICE_MAP = "AGENT_DEVICE_MAP"
    AGENT_MAX_NEW_TOKENS = "AGENT_MAX_NEW_TOKENS"
    AGENT_REPEAT_PENALTY = "AGENT_REPEAT_PENALTY"
    AGENT_TEMPERATURE = "AGENT_TEMPERATURE"
    AGENT_TOP_K = "AGENT_TOP_K"
    AGENT_TOP_P = "AGENT_TOP_P"
    AGENT_PROMPT_STARTUP = "AGENT_PROMPT_STARTUP"
    AGENT_PROMPT_TRANSCRIPTION = "AGENT_PROMPT_TRANSCRIPTION"

    SYNTHESIZER_DEVICE_MAP = "SYNTHESIZER_DEVICE_MAP"

    TRAINER_DEVICE_MAP = "TRAINER_DEVICE_MAP"
    TRAINER_MAX_SEQ_LENGTH = "TRAINER_MAX_SEQ_LENGTH"
    TRAINER_NUM_TRAINING_EPOCHS = "TRAINER_NUM_TRAINING_EPOCHS"


_DEBUG = os.getenv(EnvVars.DEBUG.value, "false").strip()
DEBUG = _DEBUG.lower() == "true" if _DEBUG else False


class EnvService:
    @staticmethod
    def get(key: str, default: str = None) -> str:
        assert (
            EnvVars(key) is not None
        ), f"Invalid environment variable key: {key}"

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
    def get_num(key: str, default: int | float | None = None) -> int | float:
        assert (
            EnvVars(key) is not None
        ), f"Invalid environment variable key: {key}"

        value = os.getenv(key)
        if value is None or value == "":
            if default is not None:
                os.environ[key] = str(default)
                return default
            raise ValueError(f"Environment variable '{key}' not set.")
        else:
            value = value.strip()
            return int(value) if value.find(".") == -1 else float(value)

    @staticmethod
    def find_most_recently_trained_model(directory) -> str | None:
        """
        Loads the most recent model from the specified directory.
        Assumes that the models are saved to folders which follow a regular naming convention
        which ends in a timestamp.
        """
        os.makedirs(directory, exist_ok=True)

        folders = [
            f
            for f in os.listdir(directory)
            if os.path.isdir(os.path.join(directory, f))
        ]
        # Return the alphabetically last folder name
        return directory + "/" + max(folders) if folders else None

    @staticmethod
    def is_debug() -> bool:
        return DEBUG
