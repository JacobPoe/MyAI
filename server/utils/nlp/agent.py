import os
import time

from transformers import AutoProcessor, AutoModelForMultimodalLM

from services.audio import AudioService
from services.env import EnvService, EnvVars
from services.sanitize import SanitizeService

from utils.nlp.enums import (
    AudioRequestMode,
    DeviceMap,
    Roles,
)
from utils.logger import Logger, LogLevel
from utils.nlp.synthesizer import Synthesizer


AGENT_MODEL = "google/gemma-4-E2B-it"
CURRENT_WORKING_DIRECTORY = os.getcwd()
DEVICE_MAP = EnvService.get(EnvVars.AGENT_DEVICE_MAP.value, DeviceMap.AUTO.value)
MAX_NEW_TOKENS = EnvService.get_int(EnvVars.MAX_NEW_TOKENS.value, 32)
PRETRAINED_MODEL_DIR = EnvService.get(EnvVars.PRETRAINED_MODEL_DIR.value, CURRENT_WORKING_DIRECTORY + "/.models/pretrained")
PROMPT_STARTUP = EnvService.get(EnvVars.PROMPT_STARTUP.value, "Hello :)")
PROMPT_TRANSCRIPTION = EnvService.get(EnvVars.PROMPT_TRANSCRIPTION.value, "Transcribe this.")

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
        self.processor = AutoProcessor.from_pretrained(AGENT_MODEL)

        Agent.check_and_build_model_dirs()
        pretrained_model_dir = (
            PRETRAINED_MODEL_DIR
            + "/results/"
            + AGENT_MODEL
        )

        try:
            self.record_interaction_to_history(Roles.USER, PROMPT_STARTUP)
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

    def prompt_llm(self, prompt: str | list) -> str | None:
        inputs = self.processor.apply_chat_template(
            prompt,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[-1]

        outputs = self.model.generate(**inputs, max_new_tokens=EnvService.get_int(EnvVars.MAX_NEW_TOKENS.value))
        response = self.processor.decode(outputs[0][input_len:], skip_special_tokens=False).removesuffix("<turn|>")
        return response

    def generate_reply(self, role, user_input: str | list, request_response: bool = True):
        self.record_interaction_to_history(role, user_input)

        response = self.prompt_llm(self.conversation_history)
        self.record_interaction_to_history(Roles.AGENT, response or "FAILED TO GENERATE RESPONSE")

        if request_response:
            return response
        else:
            return None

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
                    "text": PROMPT_TRANSCRIPTION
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
