import subprocess
import sys

from flask import Flask, jsonify, request
from flask_cors import CORS

from nlp.enums import TrainingRequestOpts
from services.env import EnvService, EnvVars
from services.sanitize import SanitizeService

from utils.logger import Logger, LogLevel
from utils.nlp.agent import Agent

AGENT_MODEL = "google/gemma-4-E2B-it"

DEBUG = EnvService.is_debug()
ROUTE_ASR = EnvService.get(EnvVars.ROUTE_ASR.value, "/api/v1/asr")
ROUTE_INIT_AGENT = EnvService.get(
    EnvVars.ROUTE_INIT_AGENT.value, "/api/v1/init-agent"
)
ROUTE_INIT_TRAINING = EnvService.get(
    EnvVars.ROUTE_INIT_TRAINING.value, "/api/v1/init-training"
)
ROUTE_TTS = EnvService.get(EnvVars.ROUTE_TTS.value, "/api/v1/tts")
SERVER_HOST = EnvService.get(EnvVars.SERVER_HOST.value, "0.0.0.0")
SERVER_PORT = EnvService.get_int(EnvVars.SERVER_PORT.value, 1587)


# Initialize the LLM instance
AGENT = Agent(AGENT_MODEL, DEBUG)

app = Flask(__name__)

CORS(app, resources={r"/*": {"origins": "*"}})


### GETs
####################################################################################################
@app.route(ROUTE_INIT_AGENT, methods=["GET"])
def route_agent_init():
    try:
        AGENT.init_model()
        return jsonify({"message": "Agent wake sequence initiated."}), 200
    except Exception as e:
        Logger.log(LogLevel.ERROR, f"Error waking agent, {e}")
        return jsonify({"error": "Error waking agent."}), 500


@app.route(ROUTE_INIT_TRAINING, methods=["GET"])
def route_training_init():
    try:
        resume_from_checkpoint = request.args.get(
            TrainingRequestOpts.RESUME_FROM_CHECKPOINT.value, "false"
        )
        subprocess.run(
            [
                sys.executable,
                "train_llm.py",
                AGENT_MODEL,
                resume_from_checkpoint,
            ],
            check=True,
        )
        return (
            jsonify({"message": "Training run complete."}),
            200,
        )

    except Exception as e:
        Logger.log(LogLevel.ERROR, f"Error running training sequence, {e}")
        return jsonify({"error": "Error running training sequence."}), 500


### POSTs
####################################################################################################
@app.route(ROUTE_ASR, methods=["POST"])
def route_audio_prompt():
    try:
        headers = SanitizeService.decode_headers(request.query_string)
        response = AGENT.handle_audio_prompt(request, headers)
        return jsonify(response), 200
    except Exception as e:
        Logger.log(LogLevel.ERROR, f"Error processing audio prompt, {e}")
        return jsonify({"error": "Error processing audio prompt."}), 500


@app.route(ROUTE_TTS, methods=["POST"])
def route_text_prompt():
    try:
        headers = SanitizeService.decode_headers(request.query_string)
        response = AGENT.handle_text_prompt(request, headers)
        return jsonify(response), 200
    except Exception as e:
        Logger.log(LogLevel.ERROR, f"Error processing text prompt, {e}")
        return jsonify({"error": "Error processing text prompt."}), 500


### Main
####################################################################################################
if __name__ == "__main__":
    app.run(port=SERVER_PORT, host=SERVER_HOST, debug=DEBUG, use_reloader=False)
