from enum import Enum


class AudioRequestMode(Enum):
    QUESTION = "question"
    TRANSCRIBE = "transcribe"


class ConfigType(Enum):
    AGENT = "agent"
    MODEL = "model"


class DeviceMap(Enum):
    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class PipelineFrameworks(Enum):
    PYTORCH = "pt"


class Roles(Enum):
    AGENT = "agent"
    USER = "user"

