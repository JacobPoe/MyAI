import gc
import json
import os
import time

import torch.cuda

from services.env import EnvService, EnvVars
from utils.logger import Logger, LogLevel

from datasets import load_dataset, concatenate_datasets
from enum import Enum
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)
from trl import SFTConfig, SFTTrainer

MAX_NEW_TOKENS = EnvService.get_int(EnvVars.MAX_NEW_TOKENS.value, 2500)
MAX_SEQ_LENGTH = EnvService.get_int(EnvVars.MAX_SEQ_LENGTH.value, 512)
NUM_TRAINING_EPOCHS = EnvService.get_int(EnvVars.NUM_TRAINING_EPOCHS.value, 1)
PRETRAINED_MODEL_DIR = EnvService.get(
    EnvVars.PRETRAINED_MODEL_DIR.value, "../.models/pretrained"
)
TRAINING_DEVICE_MAP = EnvService.get(EnvVars.TRAINING_DEVICE_MAP.value, "auto")

PEFT_CONFIG = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
)

TRAINING_ARGS = SFTConfig(
    output_dir=PRETRAINED_MODEL_DIR,
    num_train_epochs=NUM_TRAINING_EPOCHS,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    activation_checkpointing=True,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    optim="adamw_torch",
    max_grad_norm=0.3,
)

QUANTIZATION_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)


class Trainer:
    def __init__(self, model_id, resume_from_checkpoint):
        self.resume_from_checkpoint = resume_from_checkpoint
        self.model_id = model_id

        self.processor = None
        self.tokenizer = None
        self.trainer = None

    def start(self):
        try:
            torch.cuda.empty_cache()
            self.trainer.train(
                resume_from_checkpoint=self.resume_from_checkpoint
            )
            self.handle_training_end()
        except Exception as e:
            Logger.log(
                LogLevel.ERROR,
                f"Error during training: {e}",
            )

    def init_training_helpers(self) -> bool:
        try:
            TRAINING_ARGS.output_dir = (
                PRETRAINED_MODEL_DIR
                + "/results/"
                + self.model_id
                + "/"
                + str(time.time())
            )
            TRAINING_ARGS.logging_dir = "/logs"

            dataset_configs = Trainer.load_dataset_configs()
            dataset = Trainer.combine_datasets(dataset_configs)

            path = EnvService.find_most_recently_trained_model(
                PRETRAINED_MODEL_DIR + "/results/" + self.model_id
            )
            if path is not None:
                Logger.log(
                    LogLevel.TRAINER,
                    f"Using most recently trained model: {path}",
                )
            else:
                path = self.model_id
                Logger.log(LogLevel.TRAINER, f"Using default model: {path}")

            model = AutoModelForCausalLM.from_pretrained(
                path,
                quantization_config=QUANTIZATION_CONFIG,
                device_map=TRAINING_DEVICE_MAP,
            )
            model = prepare_model_for_kbit_training(model)
            model = get_peft_model(model, PEFT_CONFIG)
            model.print_trainable_parameters()

            self.processor = AutoProcessor.from_pretrained(path)
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            tokenized_dataset = Trainer.tokenize_dataset(
                dataset, self.tokenizer
            )

            self.trainer = SFTTrainer(
                model=model,
                args=TRAINING_ARGS,
                train_dataset=tokenized_dataset["train"],
                eval_dataset=tokenized_dataset["test"],
                quantization_config=QUANTIZATION_CONFIG,
            )
            Logger.log(LogLevel.TRAINER, "Trainer initialized successfully.")

            return True

        except Exception as e:
            Logger.log(LogLevel.ERROR, f"Error during training: {e}")
            return False

    def handle_training_end(self):
        try:
            Logger.log(LogLevel.TRAINER, "Saving model...")
            self.trainer.save_model()
            Logger.log(LogLevel.TRAINER, "Model saved successfully.")

            Logger.log(LogLevel.TRAINER, "Merging models...")
            base_model = AutoModelForMultimodalLM.from_pretrained(
                self.model_id,
                low_cpu_mem_usage=True,
                dtype=torch.bfloat16,
                device_map=TRAINING_DEVICE_MAP,
                offload_buffers=True,
            )

            peft_model = PeftModel.from_pretrained(
                base_model, TRAINING_ARGS.output_dir
            )
            merged_model = peft_model.merge_and_unload()
            merged_model.save_pretrained(
                TRAINING_ARGS.output_dir,
                safe_serialization=True,
                max_shard_size="512MB",
            )

            del base_model, peft_model, merged_model
            gc.collect()
            torch.cuda.empty_cache()

            self.processor.save_pretrained(TRAINING_ARGS.output_dir)
            Logger.log(LogLevel.TRAINER, "Models merged successfully.")
        except Exception as e:
            Logger.log(LogLevel.ERROR, f"Error saving model: {e}")

    @staticmethod
    def tokenize_dataset(dataset, t):
        """
        (param dataset): The corpus of data to be tokenized returned from combine_datasets().
        (param t): The tokenizer generated by AutoTokenizer.from_pretrained().
        """

        def tokenize_function(examples):
            # Tokenize the text, pad to max_length, and truncate if necessary
            tokenized = t(examples["text"], truncation=True)
            # For language modeling, the labels are the input_ids themselves
            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized

        return dataset.map(tokenize_function, batched=True)

    @staticmethod
    def combine_datasets(configs):
        all_datasets = []
        for config in configs:
            if (config.get("active")) is True:
                dataset = load_dataset(
                    config.get("hf_id"),
                    config.get("config_type"),
                    split=config.get("split", "train"),
                )

                # Format the text for each example into a new 'text' column
                def format_batch(batch):
                    pattern = config.get("pattern")
                    columns = config.get("columns")
                    formatted_texts = []
                    num_examples = len(batch[columns[0]])
                    for i in range(num_examples):
                        values = []
                        for col in columns:
                            val = batch[col][i]
                            if isinstance(val, dict) and "text" in val:
                                # Take the first answer if it's a list
                                values.append(
                                    val["text"][0]
                                    if isinstance(val["text"], list)
                                    and val["text"]
                                    else ""
                                )
                            else:
                                values.append(str(val))
                        formatted_texts.append(pattern.format(*values))
                    return {"text": formatted_texts}

                formatted_dataset = dataset.map(format_batch, batched=True)
                all_datasets.append(formatted_dataset)
            else:
                pass

        concatenated_dataset = concatenate_datasets(all_datasets)
        return concatenated_dataset.train_test_split(test_size=0.1, seed=67)

    @staticmethod
    def load_dataset_configs():
        datasets_path = os.path.join(
            os.path.abspath(os.path.join(__file__, "../../..")), "datasets.json"
        )
        with open(datasets_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
