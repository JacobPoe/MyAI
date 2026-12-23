from enum import Enum


class AudioRequestMode(Enum):
    QUESTION = "question"
    TRANSCRIBE = "transcribe"


class DeviceMap(Enum):
    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class PipelineFrameworks(Enum):
    PYTORCH = "pt"


class Roles(Enum):
    AGENT = "agent"
    USER = "user"
    SYSTEM = "system"


class TrainingRequestOpts(Enum):
    RESUME_FROM_CHECKPOINT = "resume_from_checkpoint"

