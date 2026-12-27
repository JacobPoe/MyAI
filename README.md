# MyAI

This project began as a way to document my progression through the IBM AI Developer certification course. As the course
progressed, I realized that the manner in which the course conducted many of its labs was not an optimal format. The
labs were performed inside in-browser virtual IDEs with no way to reference your past work. Additionally, I felt that
the labs could all be leveraged as opportunities to build out an entire AI application with multiple features, not just
a simple one-dimensional chatbot application.

MyAI has evolved to serve as a locally-hosted AI harness. Its's long-term goal is to serve as a replacement for consumer tools
in cases where a locally-hosted LLM is sufficient for the user's wants and needs, particularly on-prem data processing. Currently,
it serves as a chatbot with a React web client serving HTTP requests to a Python Flask server which instantiates an local copy of 
model [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it). The web client integrates my own npm project, [jake-compoenents](https://www.npmjs.com/package/jake-compoenents), which I created to reuse various web components across 
my personal projects. MyAI also includes  a basic training loop as part of `utils.nlp` with the intent of refining local model
behavior as-desired.

[google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) was chosen as the initial default model for two primary reasons:
1) A more powerful, refined model called [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) is the top ranking Any-to-Any model on HuggingFace at the time of E2B's implementation in this project
2) Per Gemma 4's [documentation on inference memory requirements](https://gemma.ai/models/gemma-4/#gemma-4-inference-memory-requirements), it was determined that the most capable inference run on my development machine with E2B must use 8-bit quantization

[k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) was chosen as the TTS model due to its lightweight performance and collection of available features to refine voice performance.

# How to start the project:

- TODO: Section about starting the web client
  - install npm
  - `npm install`
  - `npm run start`
- TODO: Section about starting the server
  - install python
  - set up python venv
  - pip install -r requirements.txt
  - python app.py

# Environment Variables

| Key                       | ExampleValue                    | Description                                                     |
| ------------------------- | ------------------------------- | --------------------------------------------------------------- |
| DEBUG                     | True                            | Enable or disable debug mode.                                   |
| DEFAULT_MODEL             | openai/whisper-large-v3-turbo   | Identifier of the default model to load for inference.          |
| DEVICE_MAP                | auto                            | Device mapping used for model loading (e.g., `cpu`, `cuda`).    |
| SELECTED_PRETRAINED_MODEL | local                           | User-defined name of the model being trained.                   |
| PRETRAINED_MODEL_DIR      | C:/models/pretrained            | Where on your local filesystem to save your trained models.     |
| TRAINING_ARGS_NUM_EPOCHS  | 2                               | Number of training cycles to execute when training local model. |
| MAX_NEW_TOKENS            | 128                             | Maximum number of tokens to generate per inference step.        |
| SERVER_HOST               | 0.0.0.0                         | Server address where local app is hosted.                       |
| SERVER_PORT               | 1587                            | Port number for your local application instance.                |
| ROUTE_ASR                 | /api/v1/asr                     | Endpoint for automatic-speech-recognition API.                  |
| ROUTE_IS_ALIVE            | /api/v1/is_alive                | Endpoint for health check to verify service availability.       |
| ROUTE_TTS                 | /api/v1/tts                     | Endpoint for text-to-speech API.                                |
| ROUTE_TRAINING_INIT       | /api/v1/training                | Endpoint to initialize training loop for user defined datasets. |
| STT_COMPUTATION_DEVICE    | cpu                             | Device index for stt computation (e.g., GPU).                   |
| STT_SAMPLE_RATE           | 16000                           | Sample rate for speech-to-text processing.                      |

# Datasets.json

`datasets.json` is a configuration file designed to streamline the importation of multiple datasets at run time. At a high level, each entry takes the following structure:

```
{
	name: string, // Human-readable name of the dataset.
	hf_id: string, // The ID of the dataset in Hugging Face's datasets repo.
	pattern: string, // The pattern to be used to format the dataset prior to tokenization.
	columns: string[], // The dataset's column keys, used to build the prompt input along with pattern.
	config_type: "main" | "socratic", // Required second param when calling load_dataset() for GSM8K
	reference: obj // An object containing citation data for the dataset. Provided for credit and reference.
	split: "train" | "test" // Which portion of the dataset to use for building the model
}
```

This project uses the following datasets as its baseline training data. Its import configuration can be referenced in the file `server/datasets.json`.

- [ByteDance-Seed/WideSearch](https://huggingface.co/datasets/ByteDance-Seed/WideSearch)
- [datasets-examples/doc-formats-csv-1](https://huggingface.co/datasets/datasets-examples/doc-formats-csv-1)
- [fka/awesome-chatgpt-prompts](https://huggingface.co/datasets/fka/awesome-chatgpt-prompts)
- [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/)

# System requirements
- [Cuda System Toolkit](https://developer.nvidia.com/cuda-downloads)
- [CUDA-compatible PyTorch](https://pytorch.org/)
  - Including `pytorch` in `requirements.txt` by default installs the PyTorch build which is only compatible with the CPU.
  
# TODO
- Create a logger for model CoT
- Create a spinner on the client while waiting for responses
- Add duration of thinking to client response body
- Ability to swap models (requires rewriting of agent.py to be more generic and to call methods of model-specific files)
- Configure Trainer to run on GPU
- Fix light/dark mode toggle
- UI sliders to control model parameters like max token counts and updating the API to support those params
- Make the project edit itself
- Decouple transcription and generated responses returned to web client
- Periodically save the conversation rather than all at once at shutdown
- Client requests conversation history on startup to populate UI

# Questions/Notes
- Would it be more efficient to somehow split training across CPU and GPU - GPU for training model and CPU for reviewer model?

# References
- https://gemma.ai/tuning/qlora/
- https://alan-west.hashnode.dev/how-to-fine-tune-gemma-4-on-a-gpu-with-only-8gb-of-vram

## Projects

- [Hugging Face Kernel Hub](https://huggingface.co/kernels-community)

  - [Intro wiki](https://huggingface.co/blog/hello-hf-kernels)

Have fun!
