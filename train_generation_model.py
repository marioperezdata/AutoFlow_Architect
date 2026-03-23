import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model

# ================================================
# ENTRENAMIENTO PARA GENERAR WORKFLOWS N8N
# ================================================

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"
DATA_PATH = "data/n8n_generation_dataset.jsonl"
OUTPUT_DIR = "qwen_n8n_workflow_generator_lora"

# Aumentamos para workflows completos
MAX_SEQ_LEN = 4096  # Más largo para JSONs completos

def main():
    print("="*60)
    print("🚀 ENTRENANDO MODELO PARA GENERAR WORKFLOWS N8N")
    print("="*60)
    
    # 1) Cargar dataset
    print("\n📁 Cargando dataset...")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    print(f"   Total ejemplos: {len(dataset)}")
    
    # Split 90/10 para train/validation
    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]
    print(f"   Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")
    
    # 2) Tokenizer
    print("\n🔤 Preparando tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 3) Cuantización 4-bit (QLoRA)
    print("\n⚙️ Configurando cuantización 4-bit...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,  # float16 más rápido
    )
    
    # 4) Modelo base
    print("\n🤖 Cargando modelo base...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        quantization_config=quant_config,
    )
    
    # Desactivar cache para entrenamiento
    model.config.use_cache = False
    
    # 5) Configuración LoRA optimizada para generación
    print("\n🎯 Configurando LoRA...")
    lora_config = LoraConfig(
        r=16,  # Aumentado para mejor capacidad de generación
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 6) Tokenizar dataset
    print("\n📝 Tokenizando dataset...")
    def tokenize_function(batch):
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_SEQ_LEN,
            padding="max_length",
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc
    
    train_tokenized = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )
    
    eval_tokenized = eval_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )
    
    # 7) Parámetros de entrenamiento - CORREGIDOS
    print("\n🎛️ Configurando entrenamiento...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,  # Simular batch más grande
        num_train_epochs=3,  # Más épocas para mejor aprendizaje
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        logging_steps=10,
        save_steps=50,
        # CAMBIADO: eval_strategy en lugar de evaluation_strategy
        eval_strategy="steps",  
        eval_steps=50,
        save_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        bf16=False,
        fp16=True,  # Usar fp16 para velocidad
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
    )
    
    # 8) Trainer
    print("\n🏃 Iniciando entrenamiento...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=eval_tokenized,
    )
    
    # Entrenar
    trainer.train()
    
    # Guardar modelo final
    print("\n💾 Guardando modelo...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("✅ ENTRENAMIENTO COMPLETADO")
    print("="*60)
    print(f"Modelo guardado en: {OUTPUT_DIR}")
    print("\nPara probar el modelo: python test_workflow_generation.py")

if __name__ == "__main__":
    main()