#!/usr/bin/env bash
# Crea en Ollama los modelos derivados pcg-* (mismos pesos; los LLM con num_ctx fijo en 16384 y bge-m3 en CPU)
# a partir de los Modelfiles de esta carpeta.
# Uso: ./ollama/create_models.sh   (los modelos base deben estar descargados)
set -euo pipefail
cd "$(dirname "$0")"

for modelfile in Modelfile.pcg-*; do
    name="${modelfile#Modelfile.}"
    echo "== $name"
    ollama create "$name" -f "$modelfile"
done
