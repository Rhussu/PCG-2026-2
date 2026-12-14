# Túnel SSH a Ollama en Magi: localhost:11435 en este PC -> localhost:11434 en Magi.
# Déjalo abierto mientras uses el perfil 'magi' (llm_profiles.json). Ctrl+C lo cierra.
# El usuario sale de ~/.ssh/config (o pásalo: -SshHost usuario@magi.inf.udec.cl).
param(
    [string]$SshHost = "magi.inf.udec.cl",
    [int]$LocalPort = 11435,
    [int]$RemotePort = 11434
)
Write-Host "Túnel: localhost:$LocalPort -> ${SshHost}:$RemotePort (Ctrl+C para cerrar)"
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "${LocalPort}:localhost:${RemotePort}" $SshHost
