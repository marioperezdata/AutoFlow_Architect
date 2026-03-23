# AutoFlow_Architect
Pipeline de fine-tuning sobre Qwen 2.5 7B (QLoRA) para generar workflows estructurados a partir de descripciones en lenguaje natural, orientado a automatización de procesos.

# AutoFlow Architect 

**Fine-tuning pipeline for automatic workflow generation from natural language**

Pipeline de fine-tuning sobre Qwen 2.5 7B (QLoRA) para generar workflows estructurados a partir de descripciones en lenguaje natural, orientado a automatización de procesos.

---

## Objetivo

Entrenar un modelo de lenguaje especializado que reciba una descripción como:

> *"Crea un sistema que monitorice Gmail, clasifique emails por urgencia con IA y notifique por Slack los urgentes"*

Y genere automáticamente el JSON completo del workflow, directamente importable en plataformas de automatización.

---

## Arquitectura del pipeline

```
Workflows reales (JSON)
        ↓
build_generation_dataset.py     → Dataset de entrenamiento (pares prompt → workflow)
        ↓
train_generation_model.py       → Fine-tuning QLoRA sobre Qwen 2.5 7B
        ↓
Modelo especializado (LoRA)
        ↓
test_workflow_generation_complete.py  → Generación y validación de nuevos workflows
```

---

## Estructura del proyecto

```
autoflow-architect/
├── build_generation_dataset.py      # Construcción del dataset desde workflows reales
├── train_generation_model.py        # Fine-tuning con QLoRA (Hugging Face + PEFT)
├── test_workflow_generation_complete.py  # Generación interactiva y validación
├── validate_n8n.py                  # Validador de compatibilidad de JSON
├── data/
│   ├── flows_raw/                   # Workflows originales (no incluidos)
│   ├── flows_meta/                  # Metadatos de workflows (no incluidos)
│   └── n8n_generation_dataset.jsonl # Dataset generado (no incluido)
└── qwen_n8n_workflow_generator_lora/ # Pesos del modelo entrenado (no incluidos)
```

> ⚠️ Los datos de entrenamiento y pesos del modelo no están incluidos en este repositorio.

---

## Dataset

- **61 workflows reales** como fuente de entrenamiento
- **183 ejemplos** generados con múltiples variaciones de prompt por workflow
- Prompts en 4 formatos distintos: descripción general, nodos específicos, funcional inferido y técnico estructurado
- Formato de entrenamiento: `<|system|>` → `<|user|>` → `<|assistant|>` (compatible con Qwen chat template)

---

## Stack técnico

| Componente | Tecnología |
|---|---|
| Modelo base | Qwen/Qwen2.5-Coder-7B-Instruct |
| Fine-tuning | QLoRA (LoRA r=16, alpha=32) |
| Cuantización | 4-bit NF4 (bitsandbytes) |
| Entrenamiento | Hugging Face Transformers + PEFT |
| GPU | Google Colab Pro (A100) |
| Validación | JSON schema check + n8n compatibility |

---

## Uso

### 1. Construir el dataset
```bash
# Coloca tus workflows en data/flows_raw/ y data/flows_meta/
python build_generation_dataset.py
```

### 2. Entrenar el modelo
```bash
python train_generation_model.py
```

### 3. Generar workflows
```bash
python test_workflow_generation_complete.py
```

### 4. Validar un JSON generado
```bash
python validate_n8n.py generated_workflow.json
```

---

## Requisitos

```bash
pip install torch transformers peft bitsandbytes datasets accelerate
```

GPU recomendada: A100 o equivalente (mínimo 16GB VRAM para QLoRA 4-bit)

---

## Estado del proyecto

- [x] Pipeline de construcción de dataset
- [x] Arquitectura de entrenamiento QLoRA completa
- [x] Scripts de generación y validación
- [ ] Entrenamiento del modelo (pendiente — problema con datos fuente)
- [ ] Evaluación de calidad de workflows generados
- [ ] API REST para generación en producción

---

## Autor

**Mario Pérez Ramos** — AI Engineer  
[LinkedIn](https://linkedin.com/in/mario-pérez-ramos) · [GitHub](https://github.com/marioperezdata)
