import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import uuid
from datetime import datetime

# ================================================
# TEST DE GENERACIÓN DE WORKFLOWS N8N
# ================================================

BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
LORA_PATH = "qwen_n8n_workflow_generator_lora"

def load_model():
    """Carga el modelo entrenado"""
    print("🤖 Cargando modelo...")
    
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        quantization_config=quant_config,
    )
    
    model = PeftModel.from_pretrained(
        base_model,
        LORA_PATH,
        offload_dir="offload",
        device_map="auto",
    )
    
    model.eval()
    print("✅ Modelo cargado")
    
    return tokenizer, model

def generate_workflow(description, tokenizer, model, max_tokens=3000):
    """
    Genera un workflow de n8n a partir de una descripción
    """
    system_prompt = """Eres un experto en n8n, la plataforma de automatización de workflows.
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
    
    prompt = f"""<|system|>
{system_prompt}
<|user|>
{description}
<|assistant|>
"""
    
    # Configurar pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Tokenizar
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    print(f"🔄 Generando workflow (máx {max_tokens} tokens)...")
    print("   Esto puede tomar unos minutos...")
    
    # Generar
    with torch.no_grad():
        output = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=max_tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
    
    # Decodificar
    full_response = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # Extraer la respuesta del asistente
    if "<|assistant|>" in full_response:
        assistant_response = full_response.split("<|assistant|>")[-1].strip()
    else:
        assistant_response = full_response
    
    # Limpiar marcadores de código
    if assistant_response.startswith("```json"):
        assistant_response = assistant_response[7:]
    if assistant_response.endswith("```"):
        assistant_response = assistant_response[:-3]
    
    return assistant_response.strip()

def fix_encoding(text):
    """Arregla problemas comunes de encoding UTF-8"""
    replacements = {
        'Ã¡': 'á', 'Ã©': 'é', 'Ã­': 'í', 'Ã³': 'ó', 'Ãº': 'ú',
        'Ã': 'Á', 'Ã‰': 'É', 'Ã': 'Í', 'Ã"': 'Ó', 'Ãš': 'Ú',
        'Ã±': 'ñ', 'Ã'': 'Ñ',
        'Â¿': '¿', 'Â¡': '¡',
        'â€œ': '"', 'â€': '"', 'â€™': "'", 'â€"': '—',
        'âœ…': '✅', 'ðŸŽ¯': '🎯', 'ðŸ¤–': '🤖', 'ðŸ'¬': '💬',
        'ðŸ•'': '🕐', 'ðŸ›Ÿ': '🛟', 'ðŸ"': '🔐', 'ðŸŒŸ': '🌟'
    }
    
    for old, new in replacements.items():
        text = text.replace(old, new)
    
    return text

def validate_and_save_workflow(json_string, output_file="generated_workflow.json"):
    """
    Valida y guarda el workflow generado
    """
    try:
        # Arreglar encoding
        json_string = fix_encoding(json_string)
        
        # Parsear JSON
        workflow = json.loads(json_string)
        
        # Validaciones básicas de n8n
        required_fields = ['name', 'nodes', 'connections', 'active', 'settings']
        missing = [field for field in required_fields if field not in workflow]
        
        if missing:
            print(f"⚠️ Campos faltantes en el workflow: {missing}")
            print("   (Se agregarán valores por defecto)")
            
            # Agregar campos faltantes con valores por defecto
            if 'name' not in workflow:
                workflow['name'] = "Generated Workflow"
            if 'nodes' not in workflow:
                workflow['nodes'] = []
            if 'connections' not in workflow:
                workflow['connections'] = {}
            if 'active' not in workflow:
                workflow['active'] = False
            if 'settings' not in workflow:
                workflow['settings'] = {"executionOrder": "v1"}
            if 'versionId' not in workflow:
                workflow['versionId'] = str(uuid.uuid4())
            if 'id' not in workflow:
                # Generar un ID corto aleatorio estilo n8n
                workflow['id'] = ''.join([chr(ord('a') + i % 26) for i in range(16)])
            if 'tags' not in workflow:
                workflow['tags'] = []
            if 'pinData' not in workflow:
                workflow['pinData'] = {}
            if 'meta' not in workflow:
                workflow['meta'] = {
                    "instanceId": str(uuid.uuid4())
                }
        
        # Validar nodos
        for node in workflow.get('nodes', []):
            if 'id' not in node:
                node['id'] = str(uuid.uuid4())
            if 'position' not in node:
                node['position'] = [0, 0]
            if 'type' not in node:
                print(f"⚠️ Nodo sin tipo: {node.get('name', 'Sin nombre')}")
        
        # Guardar workflow
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(workflow, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Workflow guardado en: {output_file}")
        print(f"   - Nombre: {workflow.get('name', 'Sin nombre')}")
        print(f"   - Nodos: {len(workflow.get('nodes', []))}")
        
        # Mostrar tipos de nodos
        node_types = set()
        for node in workflow.get('nodes', []):
            node_type = node.get('type', 'Unknown')
            if '.' in node_type:
                node_type = node_type.split('.')[-1]
            node_types.add(node_type)
        
        if node_types:
            print(f"   - Tipos de nodos: {', '.join(sorted(node_types))}")
        
        print(f"   - Conexiones: {len(workflow.get('connections', {}))}")
        
        return True
        
    except json.JSONDecodeError as e:
        print(f"\n❌ Error: El JSON generado no es válido")
        print(f"   {e}")
        
        # Intentar arreglar JSON incompleto
        if json_string.count('{') > json_string.count('}'):
            print("\n🔧 Intentando arreglar JSON incompleto...")
            json_string += '}' * (json_string.count('{') - json_string.count('}'))
            return validate_and_save_workflow(json_string, output_file)
        
        # Guardar el output raw para debug
        with open("generated_raw.txt", 'w', encoding='utf-8') as f:
            f.write(json_string)
        print("   Output raw guardado en: generated_raw.txt")
        
        return False

def main():
    print("="*60)
    print("🚀 GENERADOR DE WORKFLOWS N8N")
    print("="*60)
    
    # Cargar modelo
    tokenizer, model = load_model()
    
    # Ejemplos de descripciones para probar
    test_descriptions = [
        # Simple
        "Crea un workflow básico de n8n que reciba webhooks y los guarde en Google Sheets",
        
        # Chatbot
        """Genera un chatbot de atención al cliente con estas características:
        - Trigger de webhook público
        - Agente IA con OpenAI GPT-4
        - Memoria de conversación
        - Respuestas personalizadas""",
        
        # Automatización de emails
        """Necesito un workflow completo de n8n para automatización de emails que:
        - Monitoree Gmail cada 5 minutos
        - Clasifique emails por urgencia usando IA
        - Responda automáticamente a consultas comunes
        - Guarde un log en Google Sheets
        - Envíe notificaciones de Slack para emails urgentes""",
        
        # Procesamiento de documentos
        """Crea un workflow para procesar documentos PDF:
        - Reciba PDFs por upload
        - Extraiga el texto
        - Analice el contenido con IA
        - Extraiga entidades y fechas importantes
        - Guarde resultados en base de datos""",
        
        # Bot de Slack
        """Desarrolla un bot de Slack que:
        - Responda a menciones en canales
        - Use GPT-4 para generar respuestas
        - Tenga acceso a documentos de la empresa
        - Pueda buscar información en Google Drive""",
        
        # Pipeline de contenido
        """Genera un pipeline de creación de contenido:
        - Reciba topics por formulario web
        - Genere artículos con GPT-4
        - Cree imágenes con DALL-E
        - Publique en WordPress
        - Comparta en redes sociales"""
    ]
    
    print("\n📝 Selecciona una descripción para generar:")
    for i, desc in enumerate(test_descriptions, 1):
        desc_lines = desc.strip().split('\n')
        print(f"\n{i}. {desc_lines[0]}")
        if len(desc_lines) > 1:
            print(f"   {'...' if len(desc_lines) > 2 else ''}")
    
    print("\n0. Escribir descripción personalizada")
    print("Q. Salir")
    
    while True:
        choice = input("\n👉 Opción (0-6, Q): ").strip().upper()
        
        if choice == "Q":
            print("\n👋 ¡Hasta luego!")
            break
        elif choice == "0":
            print("\n📝 Escribe tu descripción (puedes usar múltiples líneas):")
            print("   (Termina con una línea vacía)")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            description = "\n".join(lines)
        elif choice in [str(i) for i in range(1, len(test_descriptions) + 1)]:
            description = test_descriptions[int(choice) - 1]
        else:
            print("❌ Opción inválida")
            continue
        
        if description:
            print(f"\n📋 Descripción seleccionada:")
            print("-" * 60)
            print(description)
            print("-" * 60)
            
            # Preguntar por el nombre del archivo
            custom_name = input("\n💾 Nombre para el archivo (Enter para 'generated_workflow.json'): ").strip()
            if not custom_name:
                output_file = "generated_workflow.json"
            else:
                if not custom_name.endswith('.json'):
                    custom_name += '.json'
                output_file = custom_name
            
            # Generar workflow
            print("\n" + "="*60)
            start_time = datetime.now()
            generated_json = generate_workflow(description, tokenizer, model)
            generation_time = (datetime.now() - start_time).total_seconds()
            print(f"⏱️ Tiempo de generación: {generation_time:.1f} segundos")
            
            # Validar y guardar
            print("\n🔍 Validando workflow generado...")
            success = validate_and_save_workflow(generated_json, output_file)
            
            if success:
                print("\n" + "="*60)
                print("🎉 ¡WORKFLOW GENERADO EXITOSAMENTE!")
                print("="*60)
                print(f"""
PRÓXIMOS PASOS:
1. Abre n8n
2. Ve a 'Workflows' > 'Import from File'
3. Selecciona '{output_file}'
4. Configura las credenciales necesarias
5. ¡Listo para usar!

NOTA: Revisa las credenciales marcadas como "CONFIGURE_ME"
""")
            else:
                print("\n⚠️ El workflow necesita ajustes manuales")
                print("   Revisa el archivo 'generated_raw.txt' para debug")
            
            # Preguntar si quiere generar otro
            another = input("\n¿Generar otro workflow? (S/N): ").strip().upper()
            if another != 'S':
                print("\n👋 ¡Hasta luego!")
                break

if __name__ == "__main__":
    main()
