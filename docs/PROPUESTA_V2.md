# Propuesta v2: `vozclon`

## Objetivo

Subir una canción y obtenerla cantada con tu voz, sin pitidos, usando modelos gratis y mantenidos. Medir calidad en vez de adivinar.

## Qué se reutiliza de la v1

- La idea del pipeline: **separar → convertir → mezclar**, detrás de FastAPI.
- Demucs para separar (ahora conservando el instrumental).
- `check_audio_quality.py` sigue sirviendo para auditar grabaciones.
- So-VITS-SVC queda en `so-vits-svc/` como legado, sin tocarlo.

## Arquitectura

```
canción.mp3
   │  vozclon/separacion.py   (Demucs htdemucs, 2 pistas: voz + instrumental)
   ▼
voz.wav ──► vozclon/tono.py ──► rango de la melodía vs. tu rango ──► semitonos (solo octavas si hay instrumental)
   │
   ▼  vozclon/motores/
   ├─ seedvc.py   Seed-VC zero-shot (10-30 s de referencia), --f0-condition True
   └─ applio.py   Applio/RVC v2 con tu .pth + .index, F0 rmvpe
   ▼
voz_convertida.wav ──► vozclon/audio.py: nivelar al volumen de la voz original + mezclar
   ▼
mezcla.wav + reporte.json (rangos, transposición, avisos)
```

- Cada motor vive en `third_party/<motor>` con **su propio venv**; `vozclon` solo arma el comando. El backend no hereda sus dependencias.
- `vozclon/api.py`: `GET /v2/motores` (qué está instalado y qué falta), `POST /v2/convertir` (archivo + motor + semitonos opcional), `GET /v2/resultado/{trabajo}`.
- `vozclon/dataset.py`: prepara tus grabaciones (mono 44.1 kHz, cortes de 3-15 s por silencio, nivel por ganancia lineal sin distorsión) y reporta minutos útiles y tu rango de notas.
- Configuración por variables de entorno (`VOZCLON_*`), sin rutas fijas de Windows.

### Por qué solo octavas con instrumental

Mover la voz 3 semitonos y dejar el instrumental original la desafina respecto a la pista. Con instrumental, `tono.py` sugiere el múltiplo de 12 más cercano y avisa si aun así la melodía queda fuera de tu rango (señal de grabar más notas en ese registro o cambiar de canción). A capella sugiere el desplazamiento exacto.

## Uso

```bash
pip install -r requirements-vozclon.txt
bash scripts/instalar_motores.sh            # clona Seed-VC y Applio en third_party/ con venvs propios

export VOZCLON_REFERENCIA=~/voz/referencia_30s.wav      # Seed-VC
export VOZCLON_SEEDVC_PYTHON=third_party/seed-vc/.venv/bin/python
python -m vozclon motores                    # qué falta
python -m vozclon dataset ~/voz/crudo data/v2/dataset   # minutos útiles + rango
python -m vozclon convertir cancion.mp3 --motor seedvc
uvicorn vozclon.api:app --port 8000
pytest tests                                 # 26 pruebas con motores simulados
```

## Plan por fases

| Fase | Qué | Necesita de ti | Criterio de éxito |
|---|---|---|---|
| 0 (hecho) | Diagnóstico, investigación, andamiaje `vozclon`, API v2, pruebas | — | 26/26 pruebas en verde |
| 1 | Instalar Seed-VC y convertir 3 canciones zero-shot | 20-30 s de tu voz cantando, en seco; GPU NVIDIA | Sin pitidos; se reconoce tu timbre |
| 2 | Dataset: grabar y preparar | 15-45 min cantando (escalas graves/agudas, vocales, frases), sin reverb ni música | `dataset` reporta ≥15 min y ≥1.5 octavas |
| 3 | Entrenar Applio (RVC v2, rmvpe, preentrenado oficial) | GPU con ≥6-8 GB recomendable; unas horas | Elegir checkpoint escuchando un clip fijo |
| 4 | Comparar Seed-VC (zero-shot y fine-tune), YingMusic-SVC y Applio | — | Similitud de hablante (resemblyzer), correlación de F0, escucha a ciegas |
| 5 (en curso) | TTS en español: Qwen3-TTS zero-shot y fine-tune (`docs/TTS_QWEN3.md`) | 5-15 s de habla + su transcripción; 10-30 min para fine-tune | `calidad`: limpio y similitud > 0.75 en frases nuevas |

## Entrenar Applio (fase 3)

Desde la UI de Applio (`./run-applio.sh`) o con `python core.py preprocess|extract|train|index` (revisa los flags con `--help`, cambian entre versiones):

1. `preprocess` con `data/v2/dataset`, 40 kHz o 48 kHz.
2. `extract` con F0 `rmvpe`.
3. `train` partiendo del preentrenado de esa frecuencia, guardando cada pocas épocas (~200-300 en total).
4. `index`, y luego `VOZCLON_MODELO_PTH` y `VOZCLON_MODELO_INDEX` apuntando a los archivos generados.

## Riesgos

- Seed-VC está archivado: fijar el commit al instalar. Si una dependencia se rompe, YingMusic-SVC es su sucesor.
- Applio en modo mantenimiento: estable, pero sin features nuevas.
- Licencias: Seed-VC es GPL-3 (se llama como proceso aparte); pesos de Seed-VC/YingMusic sin licencia declarada. Para uso personal no hay problema; para un producto, revisar.
- Clonar voces ajenas: el pipeline está pensado para **tu** voz.
