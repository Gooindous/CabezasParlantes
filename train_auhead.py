import os
import json
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_ID = "Qwen/Qwen-Audio-Chat"
DATASET_PATH = "dataset_qwen_aus.json"
OUTPUT_DIR = "./qwen_audio_auhead_lora"
MAX_LENGTH = 1152
AUDIO_BASE_DIR = r"C:\Users\Guido\Downloads\audios\Segmento de audios"


class QwenAudioAUDataset(Dataset):
    def __init__(self, json_path, tokenizer, max_length=2048):
        with open(json_path, "r", encoding="utf-8") as f:
            self.raw_data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.raw_data)

    def __getitem__(self, idx):
        messages = self.raw_data[idx]["messages"]
        user_msg = messages[0]
        assistant_msg = messages[1]

        # Extrae el nombre del archivo y lo une a tu carpeta real
        filename = os.path.basename(user_msg["audio"].replace("\\", "/"))
        audio_path = os.path.join(AUDIO_BASE_DIR, filename)

        prompt_text = user_msg["content"]
        target_text = assistant_msg["content"]

        # Formato ChatML nativo de Qwen-Audio-Chat
        user_turn = (
            f"<|im_start|>user\n"
            f"Audio 1: <audio>{audio_path}</audio>\n"
            f"{prompt_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        assistant_turn = f"{target_text}<|im_end|>\n"

        # Procesar audio y tokens mediante el tokenizador de Qwen-Audio
        audio_info = self.tokenizer.process_audio(user_turn)
        user_ids = self.tokenizer(
            user_turn, audio_info=audio_info, return_tensors="pt"
        ).input_ids[0]

        target_ids = self.tokenizer(
            assistant_turn, add_special_tokens=False, return_tensors="pt"
        ).input_ids[0]

        input_ids = torch.cat([user_ids, target_ids], dim=0)
        labels = torch.cat(
            [torch.full_like(user_ids, -100), target_ids], dim=0
        )

        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "audio_info": audio_info,
        }


def collate_fn(batch, pad_token_id):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids_list, labels_list, attention_mask_list = [], [], []

    for item in batch:
        seq_len = len(item["input_ids"])
        pad_len = max_len - seq_len
        input_ids_list.append(
            torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        )
        labels_list.append(
            torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        )
        attention_mask_list.append(
            torch.cat([torch.ones(seq_len, dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])
        )

    # Agrupar dinámicamente las claves reales que devuelve tokenizer.process_audio()
    merged_audio_info = {}
    sample_audio_info = batch[0]["audio_info"]
    if sample_audio_info:
        for key, val in sample_audio_info.items():
            if isinstance(val, torch.Tensor):
                merged_audio_info[key] = torch.cat([item["audio_info"][key] for item in batch], dim=0)
            elif isinstance(val, list):
                merged_audio_info[key] = [x for item in batch for x in item["audio_info"][key]]
            else:
                merged_audio_info[key] = [item["audio_info"][key] for item in batch]

    return {
        "input_ids": torch.stack(input_ids_list),
        "labels": torch.stack(labels_list),
        "attention_mask": torch.stack(attention_mask_list),
        "audio_info": merged_audio_info if merged_audio_info else None,
    }


def main():
    # 1. Cargar tokenizador
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eod_id

    # 2. Cuantización 4-bit para que quepa en los 8 GB de la RTX 4060
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        quantization_config=bnb_config,
        trust_remote_code=True,
    )

    # Preparar modelo cuantizado y activar ahorro de memoria en activaciones
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # Solución al error in-place de Qwen-Audio (hidden_states[i][a:b+1] = audios[idx]):
    # Clona la salida de los embeddings para que deje de ser una leaf Variable
    if hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        model.transformer.wte.register_forward_hook(
            lambda module, args, output: output.clone()
        )

    # Congelar explícitamente el codificador de audio
    if hasattr(model.transformer, "audio"):
        for param in model.transformer.audio.parameters():
            param.requires_grad = False

    # 3. Configuración LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["c_attn", "c_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. Dataset y entrenamiento
    dataset = QwenAudioAUDataset(DATASET_PATH, tokenizer, max_length=MAX_LENGTH)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        num_train_epochs=5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Modelo LoRA guardado en {OUTPUT_DIR}")


if __name__ == "__main__":
    main()