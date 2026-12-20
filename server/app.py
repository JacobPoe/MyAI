from flask import Flask, jsonify, request
from flask_cors import CORS

from services.env import EnvService, EnvVars
from services.sanitize import SanitizeService

from utils.logger import Logger, LogLevel
from utils.nlp.agent import Agent
from utils.nlp.trainer import Trainer


AGENT_MODEL = "google/gemma-4-E2B-it"
DEBUG = EnvService.is_debug()
ROUTE_ASR = EnvService.get(EnvVars.ROUTE_ASR.value, "/api/v1/asr")
ROUTE_INIT_AGENT = EnvService.get(EnvVars.ROUTE_INIT_AGENT.value, "/api/v1/init-agent")
ROUTE_TRAINING_INIT = EnvService.get(EnvVars.ROUTE_TRAINING_INIT.value, "/api/v1/training")
ROUTE_TTS = EnvService.get(EnvVars.ROUTE_TTS.value, "/api/v1/tts")
SERVER_HOST = EnvService.get(EnvVars.SERVER_HOST.value, "0.0.0.0")
SERVER_PORT = EnvService.get_int(EnvVars.SERVER_PORT.value, 1587)


# Initialize the LLM instance
agent = Agent(AGENT_MODEL, DEBUG)

# Initialize the dataset training module
trainer = Trainer(model=agent.model, model_id="google/gemma-4-E2B-it")

app = Flask(__name__)

CORS(app, resources={r"/*": {"origins": "*"}})

### GETs
####################################################################################################
@app.route(ROUTE_TRAINING_INIT, methods=["GET"])
def route_training_init():
    try:
        trainer.handle_training_start(request)
        return (
            jsonify(
                {
                    "message": "Training sequence completed. Please validate your results."
                }
            ),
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
        response = agent.handle_audio_prompt(request, headers)
        return jsonify(response), 200
    except Exception as e:
        Logger.log(LogLevel.ERROR, f"Error processing audio prompt, {e}")
        return jsonify({"error": "Error processing audio prompt."}), 500


@app.route(ROUTE_TTS, methods=["POST"])
def route_text_prompt():
    try:
        headers = SanitizeService.decode_headers(request.query_string)
        response = agent.handle_text_prompt(request, headers)
        return jsonify(response), 200
    except Exception as e:
        Logger.log(LogLevel.ERROR, f"Error processing text prompt, {e}")
        return jsonify({"error": "Error processing text prompt."}), 500


### Main
####################################################################################################
if __name__ == "__main__":
    app.run(port=SERVER_PORT, host=SERVER_HOST, debug=DEBUG, use_reloader=False)
