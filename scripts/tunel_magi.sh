#!/usr/bin/env sh
# Túnel SSH a Ollama en Magi: localhost:11435 en este PC -> localhost:11434 en Magi.
# Déjalo abierto mientras uses el perfil 'magi' (llm_profiles.json). Ctrl+C lo cierra.
# Uso: scripts/tunel_magi.sh [host] [puerto_local] [puerto_remoto]
HOST="${1:-magi.inf.udec.cl}"
LOCAL_PORT="${2:-11435}"
REMOTE_PORT="${3:-11434}"
echo "Túnel: localhost:${LOCAL_PORT} -> ${HOST}:${REMOTE_PORT} (Ctrl+C para cerrar)"
exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "${LOCAL_PORT}:localhost:${REMOTE_PORT}" "$HOST"
