import os
import time

from transformers import AutoProcessor, AutoModelForMultimodalLM

from services.audio import AudioService
from services.env import EnvService, EnvVars
from utils.nlp.enums import (
    AudioRequestMode,
    Roles,
)
from utils.logger import Logger, LogLevel
from utils.nlp.synthesizer import Synthesizer


CURRENT_WORKING_DIRECTORY = os.getcwd()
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

    def __init__(self, agent_model, device_map, debug: bool = False):
        self.agent_model = agent_model
        self.conversation_history = []
        self.DEBUG = debug
        self.device_map = device_map
        self.model = None
        self.processor = AutoProcessor.from_pretrained(agent_model)

        Agent.check_and_build_model_dirs()
        self.pretrained_model_dir = (
            PRETRAINED_MODEL_DIR
            + "/results/"
            + agent_model
        )

        self.synthesizer = Synthesizer()

    def __del__(self):
        if os.path.isfile("debug.wav"):
            os.remove("debug.wav")

        Logger.save_log(LogLevel.AGENT, self.conversation_history)
        Logger.log(LogLevel.AGENT, "Agent instance destroyed.")

    def init_model(self):
        self.record_interaction_to_history(Roles.SYSTEM, PROMPT_STARTUP)

        path = Agent.find_most_recently_trained_model(self.pretrained_model_dir, self.agent_model)
        if path is not None:
            Logger.log(
                LogLevel.AGENT,
                f"Using most recently trained model: {path}",
            )
        else:
            path = self.agent_model
            Logger.log(LogLevel.AGENT, f"Using default model: {path}")

        try:
            self.model = AutoModelForMultimodalLM.from_pretrained(
                path,
                dtype="auto",
                device_map=self.device_map,
            )
        except Exception as e:
            Logger.log(
                LogLevel.WARN,
                "Failed to initialize model from path: {}. Falling back to default model: {}.\nError: {}"
                    .format(path, self.agent_model, e)
            )
            self.model = AutoModelForMultimodalLM.from_pretrained(
                self.agent_model,
                dtype="auto",
                device_map=self.device_map
            )


    def prompt_llm(self, prompt: list) -> str:
        if self.model is None:
            self.init_model()

        inputs = self.processor.apply_chat_template(
            prompt,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[-1]

        outputs = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        response = self.processor.decode(outputs[0][input_len:], skip_special_tokens=False).removesuffix("<turn|>")
        return response


    def generate_reply(self, role, user_input: str, request_response: bool = True):
        self.record_interaction_to_history(role, user_input)
        response = self.prompt_llm(self.conversation_history)
        self.record_interaction_to_history(Roles.AGENT, response or "FAILED TO GENERATE RESPONSE")

        if request_response:
            return response
        else:
            return None


    def handle_audio_prompt(self, request, headers):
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

        transcription = self.prompt_llm(
            [
                {
                    "role": Roles.SYSTEM,
                    "content": [
                        {
                            "type": "text",
                            "text": PROMPT_TRANSCRIPTION
                        },
                        {
                            "type": "audio",
                            "audio": "debug.wav"
                        }
                    ]
                }
            ]
        )

        reply = self.generate_reply(Roles.USER, transcription)
        return self.build_response(headers, reply, transcription)


    def handle_text_prompt(self, request, headers):
        assert (
            request.form.get("userMessage") is not None
        ), "User message must be provided."
        assert headers.get("mode") is not None, "Request mode must be specified."
        assert AudioRequestMode(headers.get("mode")), "Invalid request mode specified."

        if self.DEBUG:
            Logger.log(LogLevel.DEBUG, f"Request headers: {headers}")

        reply = self.generate_reply(Roles.USER, request.form.get("userMessage"))
        return self.build_response(headers, reply, None)


    def record_interaction_to_history(self, role: Roles, content: str):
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


    def build_response(self, headers, reply = None, transcription = None):
        narrate_response = headers.get("narrateResponse").lower() == "true"
        response = {}

        # Return no audio data unless requested
        audio_string_base64 = None
        if narrate_response:
            if self.synthesizer.tts_model is None:
                self.synthesizer.init_tts_model()

            audio_string_base64 = self.synthesizer.text_to_speech(reply)

        if reply is not None:
            response["reply"] = reply
        if transcription is not None:
            response["transcription"] = transcription
        if audio_string_base64 is not None:
            response["audio"] = audio_string_base64

        return response


    @staticmethod
    def check_and_build_model_dirs():
        os.makedirs(PRETRAINED_MODEL_DIR, exist_ok=True)
        os.makedirs(PRETRAINED_MODEL_DIR + "/logs", exist_ok=True)
        os.makedirs(PRETRAINED_MODEL_DIR + "/results", exist_ok=True)


    @staticmethod
    def find_most_recently_trained_model(directory, model_name) -> str | None:
        """
        Loads the most recent model from the specified directory.
        Assumes that the models are saved to folders which follow a regular naming convention
        which ends in a timestamp.
        """
        os.makedirs(PRETRAINED_MODEL_DIR + "/results/" + model_name, exist_ok=True)

        folders = [
            f
            for f in os.listdir(directory)
            if os.path.isdir(os.path.join(directory, f))
        ]
        # Return the alphabetically last folder name
        return directory + "/" + max(folders) if folders else None
