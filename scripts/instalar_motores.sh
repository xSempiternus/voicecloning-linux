#!/usr/bin/env bash
# Clona Seed-VC y Applio en third_party/, cada uno con su propio venv.
# Revisa lo que hace antes de correrlo: descarga código y dependencias de terceros.
set -euo pipefail
RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
TP="$RAIZ/third_party"
mkdir -p "$TP"

if [ ! -d "$TP/seed-vc" ]; then
  git clone --depth 1 https://github.com/Plachtaa/seed-vc.git "$TP/seed-vc"
fi
echo "Seed-VC en commit: $(git -C "$TP/seed-vc" rev-parse --short HEAD) (repo archivado: anota este commit)"
python3 -m venv "$TP/seed-vc/.venv"
"$TP/seed-vc/.venv/bin/pip" install --upgrade pip
"$TP/seed-vc/.venv/bin/pip" install -r "$TP/seed-vc/requirements.txt"

if [ ! -d "$TP/Applio" ]; then
  git clone --depth 1 https://github.com/IAHispano/Applio.git "$TP/Applio"
fi
(cd "$TP/Applio" && ./run-install.sh)

cat <<MSG

Listo. Exporta:
  export VOZCLON_SEEDVC_PYTHON=$TP/seed-vc/.venv/bin/python
  export VOZCLON_APPLIO_PYTHON=$TP/Applio/.venv/bin/python   # verifica la ruta del venv que creó run-install.sh
  export VOZCLON_REFERENCIA=/ruta/a/tu_voz_cantando_20-30s.wav
Luego: python -m vozclon motores
MSG
