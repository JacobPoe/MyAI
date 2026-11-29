import json
import os
import time

from transformers import AutoProcessor, AutoModelForMultimodalLM

from services.audio import AudioService
from services.env import EnvService, EnvVars
from services.sanitize import SanitizeService

from utils.nlp.enums import (
    AudioRequestMode,
    ConfigType,
    DeviceMap,
    Roles,
)
from utils.logger import Logger, LogLevel
from utils.nlp.synthesizer import Synthesizer


AGENT_MODEL = "google/gemma-4-E2B-it"
CURRENT_WORKING_DIRECTORY = os.getcwd()
DEVICE_MAP = EnvService.get(EnvVars.DEVICE_MAP.value, DeviceMap.AUTO.value)
MAX_NEW_TOKENS = EnvService.get_int(EnvVars.MAX_NEW_TOKENS.value, 32)
PRETRAINED_MODEL_DIR = EnvService.get(EnvVars.PRETRAINED_MODEL_DIR.value, CURRENT_WORKING_DIRECTORY + "/.models/pretrained")


class Agent:
    """
    The base model which interacts with the user via the web client.
    Long-term, Agent will be able to parse user input, determine if the input is a general text generation request
    (i.e. a question or ongoing conversation), or a task request. If the request is a task, Agent will leverage the base
    model to determine the steps required to complete this task, leverage any pipelines in the .nlp package, and return
    a response to the user via the web client.
    """

    def __init__(self, debug: bool = False):
        self.agent_config = None
        self.conversation_history = []
        self.DEBUG = debug
        self.model = None
        self.model_config = None
        self.processor = AutoProcessor.from_pretrained(AGENT_MODEL)

        Agent.check_and_build_model_dirs()
        pretrained_model_dir = (
            PRETRAINED_MODEL_DIR
            + "/results/"
            + AGENT_MODEL
        )

        try:
            self.init_model(pretrained_model_dir)
            self.synthesizer = Synthesizer()
        except Exception as e:
            Logger.log(
                LogLevel.ERROR,
                "Failed to load agent providers from path: {}. Providers will be loaded using default pretrained model. Error: {}".format(
                    pretrained_model_dir, e
                ),
            )

    def __del__(self):
        if os.path.isfile("debug.wav"):
            os.remove("debug.wav")

        Logger.save_log(LogLevel.AGENT, self.conversation_history)
        Logger.log(LogLevel.AGENT, "Agent instance destroyed.")

    def init_model(self, model_dir: str | None):
        path = Agent.load_most_recently_trained_model(model_dir)
        if path is not None:
            Logger.log(
                LogLevel.AGENT,
                f"Using most recently trained model: {path}",
            )
        else:
            path = AGENT_MODEL
            Logger.log(LogLevel.AGENT, f"Using default model: {path}")

        self.model = AutoModelForMultimodalLM.from_pretrained(
            path,
            dtype="auto",
            device_map=DEVICE_MAP,
        )

        self.model_config = self.load_config(ConfigType.MODEL.value)

    def generate_reply(self, role, user_input: str | list):
        self.record_interaction_to_history(role, user_input)

        inputs = self.processor.apply_chat_template(
            self.conversation_history,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[-1]

        outputs = self.model.generate(**inputs, max_new_tokens=EnvService.get_int(EnvVars.MAX_NEW_TOKENS.value))
        response = self.processor.decode(outputs[0][input_len:], skip_special_tokens=False).removesuffix("<turn|>")

        self.record_interaction_to_history(Roles.AGENT, response)
        return response


    def handle_audio_prompt(self, request):
        headers = SanitizeService.decode_headers(request.query_string)
        if self.DEBUG:
            Logger.log(
                LogLevel.AGENT,
                f"Handling audio prompt of type '{headers.get("mode")}'",
            )
            Logger.log(LogLevel.DEBUG, f"Request headers: {headers}")

        assert headers.get("mode") is not None, "Request mode must be specified."
        assert AudioRequestMode(headers.get("mode")), "Invalid request mode specified."

        raw_audio = request.get_data(cache=False)
        AudioService.load_audio(raw_audio)

        # Prompt the model using the .wav file created by AudioService above
        transcription = self.generate_reply(
            Roles.USER,
            [
                {
                    "type": "text",
                    "text": "Transcribe the contents of the associated audio file, `debug.wav`."
                },
                {
                    "type": "audio",
                    "audio": "debug.wav"
                }
            ]
        )

        reply = self.generate_reply(
            Roles.USER,
            [
                {
                    "type": "text",
                    "text": "respond to the following prompt"
                },
                {
                    "type": "text",
                    "text": transcription
                }
            ]
        )

        audio = None
        if headers.get("narrateResponse").lower() == "true":
            audio = self.synthesizer.generate_audio(reply)

        return {
            "reply": reply,
            "audio": audio,
            "transcription": transcription
        }

    def handle_text_prompt(self, request):
        headers = SanitizeService.decode_headers(request.query_string)
        assert (
            request.form.get("userMessage") is not None
        ), "User message must be provided."
        assert headers.get("mode") is not None, "Request mode must be specified."
        assert AudioRequestMode(headers.get("mode")), "Invalid request mode specified."

        if self.DEBUG:
            Logger.log(LogLevel.DEBUG, f"Request headers: {headers}")

        # Generate the reply and save it to the response
        reply = self.generate_reply(Roles.USER, request.form.get("userMessage"))
        # Return no audio data unless requested
        audio_base64 = None

        # If the user requested an STT response
        if headers.get("narrateResponse") == "true":
            audio_base64 = self.synthesizer.generate_audio(reply)

        return {"reply": reply, "audio": audio_base64}

    def load_config(self, config_type: str):
        config_path = os.path.join(
            os.path.abspath(os.path.join(__file__, "../../../config")),
            f"{config_type}.json",
        )
        if self.DEBUG:
            Logger.log(
                LogLevel.DEBUG,
                f"Loading {config_type} config from: {config_path}",
            )
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            if self.DEBUG:
                Logger.log(LogLevel.DEBUG, f"{config_type} config loaded: {config}")
            return config
        except FileNotFoundError:
            Logger.log(
                LogLevel.ERROR,
                f"Config file {config_path} not found.",
            )
            return None

    def record_interaction_to_history(self, role: Roles, content: str | list):
        self.conversation_history.append(
            {
                "timestamp": int(time.time()),
                "role": role.value,
                "content": content,
            }
        )
        if self.DEBUG:
            Logger.log(
                LogLevel.AGENT,
                f"Interaction saved: {self.conversation_history[-1]}",
            )

    def wake_agent(self):
        """
        A bootstrapping method to instantiate the agent with the default model and a user-defined config.
        """
        try:
            self.agent_config = self.load_config(ConfigType.AGENT.value)
            startup_prompt = self.agent_config.get("startup_prompt", "")
            startup_msg = self.generate_reply(Roles.USER, startup_prompt)
            self.record_interaction_to_history(Roles.AGENT, startup_msg)

            return startup_msg

        except Exception as e:
            Logger.log(
                LogLevel.ERROR,
                f"Failed to initialize agent. Initial prompts may take longer than expected. Error: {e}",
            )

    @staticmethod
    def check_and_build_model_dirs():
        os.makedirs(PRETRAINED_MODEL_DIR, exist_ok=True)
        os.makedirs(PRETRAINED_MODEL_DIR + "/logs", exist_ok=True)
        os.makedirs(PRETRAINED_MODEL_DIR + "/results", exist_ok=True)

    @staticmethod
    def load_most_recently_trained_model(directory):
        """
        Loads the most recent model from the specified directory.
        Assumes that the models are saved to folders which follow a regular naming convention
        which ends in a timestamp.
        """
        os.makedirs(PRETRAINED_MODEL_DIR + "/results/" + AGENT_MODEL, exist_ok=True)

        folders = [
            f
            for f in os.listdir(directory)
            if os.path.isdir(os.path.join(directory, f))
        ]
        # Return the alphabetically last folder name
        return directory + "/" + max(folders) if folders else None
