#!/usr/bin/env bash
# Instala Qwen3-TTS (texto → tu voz) en third_party/qwen3-tts con su propio venv.
# Pensado para Linux/WSL con GPU NVIDIA. Revisa lo que hace antes de correrlo:
# descarga paquetes de PyPI y el repo oficial (para los scripts de fine-tune).
# Los pesos (~4 GB el 1.7B) se bajan de Hugging Face la primera vez que hablas.
#
#   bash scripts/instalar_qwen3tts.sh            # instala
#   FLASH=1 bash scripts/instalar_qwen3tts.sh    # además flash-attn (menos VRAM; compila, tarda)
set -euo pipefail
RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$RAIZ/third_party/qwen3-tts"
PY="$(command -v python3.12 || command -v python3)"   # el README de Qwen3-TTS recomienda 3.12
mkdir -p "$DIR"

"$PY" -m venv "$DIR/.venv"
"$DIR/.venv/bin/pip" install --upgrade pip
"$DIR/.venv/bin/pip" install -U "qwen-tts==0.1.1"
if [ "${FLASH:-0}" = "1" ]; then
  MAX_JOBS="${MAX_JOBS:-4}" "$DIR/.venv/bin/pip" install -U flash-attn --no-build-isolation
fi

if [ ! -d "$DIR/repo" ]; then
  git clone --depth 1 https://github.com/QwenLM/Qwen3-TTS.git "$DIR/repo"   # finetuning/
fi
echo "Qwen3-TTS (repo) en commit: $(git -C "$DIR/repo" rev-parse --short HEAD)"
"$DIR/.venv/bin/python" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

cat <<MSG

Listo. Exporta (o ponlo en tu ~/.bashrc):
  export VOZCLON_REFERENCIA_HABLA=/ruta/a/tu_voz_hablando_5-15s.wav
  export VOZCLON_REFERENCIA_HABLA_TEXTO=/ruta/a/transcripcion_exacta.txt
  # con poca VRAM: export VOZCLON_TTS_MODELO=Qwen/Qwen3-TTS-12Hz-0.6B-Base
Para medir similitud de hablante en el venv del proyecto:  pip install -r requirements-calidad.txt
Luego:
  python -m vozclon motores
  python -m vozclon hablar "Hola, soy Nico y esta es mi voz clonada." --salida prueba.wav
MSG
