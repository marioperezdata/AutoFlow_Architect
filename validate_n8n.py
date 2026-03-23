import json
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
