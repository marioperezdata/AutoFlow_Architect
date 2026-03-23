import os
import json
import glob
from pathlib import Path

# ================================================
# DATASET BUILDER PARA GENERAR WORKFLOWS N8N
# ================================================

RAW_DIR = os.path.join("data", "flows_raw")
META_DIR = os.path.join("data", "flows_meta")
OUT_PATH = os.path.join("data", "n8n_generation_dataset.jsonl")

# System prompt mejorado para generación
SYSTEM_PROMPT = """Eres un experto en n8n, la plataforma de automatización de workflows.
Tu especialidad es crear workflows completos y funcionales de n8n en formato JSON que sean directamente importables en la plataforma.

CAPACIDADES:
- Conoces todos los tipos de nodos de n8n (triggers, actions, AI, databases, etc.)
- Entiendes la estructura exacta del JSON de n8n
- Generas IDs únicos, posiciones visuales y conexiones correctas
- Configuras los parámetros apropiados para cada tipo de nodo

REGLAS:
1. El JSON debe ser 100% compatible con n8n
2. Usa las versiones correctas de los nodos
3. Las credenciales deben marcarse como "CONFIGURE_ME" o placeholders
4. Las posiciones deben estar bien distribuidas para visualización clara
5. Todas las conexiones entre nodos deben estar correctamente definidas"""

def create_workflow_descriptions():
    """
    Crear descripciones naturales y técnicas para cada workflow
    Basadas en los archivos META que ya tienes
    """
    descriptions = {}
    
    # Leer todos los archivos meta para extraer información
    meta_files = glob.glob(os.path.join(META_DIR, "*.json"))
    
    for meta_path in meta_files:
        name = os.path.basename(meta_path).replace('.json', '')
        
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta_data = json.load(f)
            
            # Extraer información del meta para crear descripción
            workflow_name = meta_data.get('name', name)
            nodes = meta_data.get('nodes', [])
            
            # Analizar tipos de nodos
            node_types = set()
            for node in nodes:
                node_type = node.get('type', '').split('.')[-1] if '.' in node.get('type', '') else node.get('type', '')
                node_types.add(node_type)
            
            # Crear descripción basada en el contenido
            descriptions[name] = {
                "title": workflow_name,
                "nodes_count": len(nodes),
                "node_types": list(node_types),
                "meta_simplified": meta_data  # Guardamos el meta como referencia
            }
            
        except Exception as e:
            print(f"⚠️ Error leyendo {meta_path}: {e}")
    
    return descriptions

def generate_prompts_from_meta(meta_data, workflow_name):
    """
    Genera diferentes tipos de prompts a partir del meta
    """
    prompts = []
    
    # Analizar el workflow
    nodes = meta_data.get('nodes', [])
    connections = meta_data.get('connections', {})
    
    # Identificar componentes principales
    triggers = [n for n in nodes if 'trigger' in n.get('type', '').lower() or 'webhook' in n.get('type', '').lower()]
    ai_nodes = [n for n in nodes if 'ai' in n.get('type', '').lower() or 'agent' in n.get('type', '').lower() or 'openai' in n.get('type', '').lower()]
    db_nodes = [n for n in nodes if 'database' in n.get('type', '').lower() or 'sheets' in n.get('type', '').lower() or 'supabase' in n.get('type', '').lower()]
    
    # Prompt 1: Descripción general basada en el nombre y componentes
    components = []
    if triggers:
        components.append(f"{len(triggers)} trigger(s)")
    if ai_nodes:
        components.append(f"{len(ai_nodes)} nodo(s) de IA")
    if db_nodes:
        components.append(f"{len(db_nodes)} nodo(s) de base de datos")
    
    prompt1 = f"Crea un workflow de n8n llamado '{workflow_name}' que incluya: {', '.join(components) if components else 'los componentes necesarios'}."
    
    # Prompt 2: Basado en los tipos de nodos específicos
    node_names = [n.get('name', '') for n in nodes if n.get('name')]
    if node_names:
        prompt2 = f"Genera un workflow n8n con estos nodos: {', '.join(node_names[:5])}{'...' if len(node_names) > 5 else ''}. El workflow debe llamarse '{workflow_name}'."
    else:
        prompt2 = prompt1
    
    # Prompt 3: Descripción funcional inferida
    functional_desc = infer_workflow_purpose(meta_data)
    prompt3 = f"Necesito un workflow de n8n para {functional_desc}"
    
    # Prompt 4: Formato técnico con el meta simplificado
    prompt4 = f"""Crea un workflow de n8n basado en esta estructura:
Nombre: {workflow_name}
Nodos: {len(nodes)} nodos
Tipos principales: {', '.join(set([n.get('type', '').split('.')[-1] for n in nodes][:5]))}
El workflow debe ser completamente funcional e importable."""
    
    return [prompt1, prompt2, prompt3, prompt4]

def infer_workflow_purpose(meta_data):
    """
    Intenta inferir el propósito del workflow basándose en los nodos
    """
    nodes = meta_data.get('nodes', [])
    workflow_name = meta_data.get('name', '').lower()
    
    # Análisis básico del propósito
    if 'chatbot' in workflow_name or 'chat' in workflow_name:
        if 'rag' in workflow_name or any('vector' in n.get('type', '').lower() for n in nodes):
            return "un chatbot inteligente con búsqueda en base de conocimiento (RAG)"
        return "un chatbot de atención al cliente"
    elif 'email' in workflow_name:
        return "automatización de procesamiento de emails"
    elif 'slack' in workflow_name:
        return "un bot de Slack para el equipo"
    elif 'api' in workflow_name:
        return "integración con APIs externas"
    elif any('sheets' in n.get('type', '').lower() for n in nodes):
        return "automatización con Google Sheets"
    elif any('webhook' in n.get('type', '').lower() for n in nodes):
        return "procesamiento de webhooks"
    else:
        return "automatización de procesos"

def main():
    """
    Construye el dataset invertido para generar workflows
    """
    print("="*60)
    print("🚀 CONSTRUYENDO DATASET PARA GENERAR WORKFLOWS N8N")
    print("="*60)
    
    raw_files = glob.glob(os.path.join(RAW_DIR, "*.json"))
    meta_files = glob.glob(os.path.join(META_DIR, "*.json"))
    
    if not raw_files:
        print("❌ No se han encontrado JSON en data/flows_raw.")
        return
    
    if not meta_files:
        print("❌ No se han encontrado JSON en data/flows_meta.")
        return
    
    print(f"📁 Encontrados: {len(raw_files)} workflows raw, {len(meta_files)} meta")
    
    # Obtener descripciones de los meta
    descriptions = create_workflow_descriptions()
    
    num_examples = 0
    examples_detail = []
    
    with open(OUT_PATH, "w", encoding="utf-8") as out_f:
        for raw_path in raw_files:
            name = os.path.basename(raw_path)
            meta_path = os.path.join(META_DIR, name)
            
            if not os.path.exists(meta_path):
                print(f"[AVISO] No hay meta para {name}, se salta.")
                continue
            
            # Cargar ambos archivos
            with open(raw_path, "r", encoding="utf-8") as f:
                raw_json = json.load(f)
            with open(meta_path, "r", encoding="utf-8") as f:
                meta_json = json.load(f)
            
            workflow_name = raw_json.get('name', name.replace('.json', ''))
            
            # Generar múltiples prompts para variedad
            prompts = generate_prompts_from_meta(meta_json, workflow_name)
            
            # Crear ejemplos de entrenamiento con diferentes prompts
            for i, prompt in enumerate(prompts[:3]):  # Usar 3 variaciones por workflow
                # Formato para Qwen
                text = (
                    "<|system|>\n"
                    + SYSTEM_PROMPT
                    + "\n<|user|>\n"
                    + prompt
                    + "\n<|assistant|>\n"
                    + "```json\n"
                    + json.dumps(raw_json, ensure_ascii=False, indent=2)
                    + "\n```"
                )
                
                example = {"text": text}
                out_f.write(json.dumps(example, ensure_ascii=False) + "\n")
                num_examples += 1
                
                # Guardar detalles para reporte
                if i == 0:  # Solo para el primer prompt de cada workflow
                    examples_detail.append({
                        "workflow": workflow_name,
                        "nodes": len(raw_json.get('nodes', [])),
                        "prompt_sample": prompt[:100] + "..." if len(prompt) > 100 else prompt
                    })
    
    print(f"\n✅ Dataset generado en: {OUT_PATH}")
    print(f"📊 Total de ejemplos: {num_examples}")
    print(f"📁 Workflows únicos: {len(examples_detail)}")
    
    # Mostrar resumen
    print("\n📋 RESUMEN DE WORKFLOWS INCLUIDOS:")
    print("-" * 60)
    for detail in examples_detail[:10]:  # Mostrar primeros 10
        print(f"• {detail['workflow'][:40]:<40} | {detail['nodes']} nodos")
    if len(examples_detail) > 10:
        print(f"  ... y {len(examples_detail) - 10} workflows más")
    
    # Guardar metadatos del dataset
    metadata = {
        "total_examples": num_examples,
        "unique_workflows": len(examples_detail),
        "examples_per_workflow": num_examples // len(examples_detail) if examples_detail else 0,
        "workflows": examples_detail
    }
    
    metadata_path = OUT_PATH.replace('.jsonl', '_metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"\n📝 Metadata guardado en: {metadata_path}")
    
    # Crear script de validación
    create_validation_script()
    
    print("\n" + "="*60)
    print("✅ DATASET LISTO PARA ENTRENAMIENTO")
    print("="*60)
    print(f"""
PRÓXIMOS PASOS:
1. Entrena el modelo con: python train_qwen_lora_generation.py
2. El modelo aprenderá a generar workflows desde descripciones
3. Prueba con: python test_generation.py

NOTAS:
- Cada workflow tiene {num_examples // len(examples_detail) if examples_detail else 'N/A'} variaciones de prompt
- Los prompts van desde descripciones simples hasta técnicas
- El output siempre es el JSON completo de n8n
""")

def create_validation_script():
    """
    Crea un script para validar que los JSONs generados son válidos
    """
    script_content = '''import json
import sys

def validate_n8n_json(filepath):
    """Valida que un JSON sea compatible con n8n"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Validaciones básicas de n8n
        required = ['name', 'nodes', 'connections', 'active', 'settings']
        missing = [field for field in required if field not in data]
        
        if missing:
            print(f"❌ Campos faltantes: {missing}")
            return False
        
        if not isinstance(data['nodes'], list):
            print("❌ 'nodes' debe ser una lista")
            return False
        
        if not isinstance(data['connections'], dict):
            print("❌ 'connections' debe ser un diccionario")
            return False
        
        print(f"✅ JSON válido para n8n con {len(data['nodes'])} nodos")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    if len(sys.argv) > 1:
        validate_n8n_json(sys.argv[1])
    else:
        print("Uso: python validate_n8n.py <archivo.json>")
'''
    
    with open("validate_n8n.py", "w", encoding="utf-8") as f:
        f.write(script_content)
    print("📝 Script de validación creado: validate_n8n.py")

if __name__ == "__main__":
    main()
