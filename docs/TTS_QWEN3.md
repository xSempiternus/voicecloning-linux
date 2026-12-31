# Tu voz hablada con calidad tipo ElevenLabs: Qwen3-TTS

_30-dic-2026. Revisión de modelos open source y decisión para `vozclon`._

## Qué se pedía y qué había

ElevenLabs hace **texto → tu voz** (Instant Voice Clone con ~1 min de audio y Professional Voice Clone con ~30 min). Lo que tenía el repo no hace eso:

| Método del repo | Qué hace | Problema para este objetivo |
|---|---|---|
| So-VITS-SVC (v1) | Convierte una voz en la tuya | Necesita alguien que hable o cante primero; nunca sonó bien (pitidos, ver `DIAGNOSTICO_E_INVESTIGACION.md`) |
| Seed-VC / Applio (v2) | Convierte canto en tu voz | Igual: conversión, no lee texto |

Por eso se suma un **motor TTS** y una **métrica** para comparar todo con números.

## Candidatos open source (fuentes leídas dic-2026)

| Modelo | Licencia de pesos | Español | Clonación con tu audio | Notas |
|---|---|---|---|---|
| **Qwen3-TTS 1.7B Base** | Apache-2.0 | Sí | 3-15 s + transcripción; fine-tune de 1 hablante | Único con cifras en español en su paper (SIM 0.814, WER 1.13, medido por los autores). `pip install qwen-tts`. **Elegido.** |
| VoxCPM2 | Apache-2.0 | Sí | Clip corto; LoRA 5-50 clips | 48 kHz; buena segunda opción si Qwen3 no convence |
| Chatterbox Multilingual (+ es-MX/LatAm) | MIT | Sí | ~10 s | Fácil, pero agrega marca de agua a todo audio |
| Voxtral TTS (Mistral, 4B) | CC BY-NC 4.0 | Sí | **No con pesos abiertos** (solo 20 voces prediseñadas; clonar es en su consola) | Gana a ElevenLabs Flash en 87.8 % de pruebas a ciegas en español (paper de Mistral), pero no sirve para tu voz offline |
| Fish Speech / OpenAudio S1 | CC BY-NC | Sí | ~10 s | No comercial |
| F5-TTS + F5-Spanish | No comercial | Sí (datos chilenos) | Segundos | Bueno para uso personal; licencia limitada |
| XTTS-v2 | No comercial | Sí | 6 s | Superado por los anteriores |

Fuentes: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [paper](https://arxiv.org/pdf/2601.15621v1), [qwen-tts en PyPI](https://pypi.org/project/qwen-tts/), [Voxtral-4B-TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603), [VoxCPM](https://github.com/OpenBMB/VoxCPM), [Chatterbox](https://github.com/resemble-ai/chatterbox), [ranking CodeSOTA](https://www.codesota.com/speech/best-for-voice-cloning), y la tabla 3b de `DIAGNOSTICO_E_INVESTIGACION.md`.

### Por qué Qwen3-TTS

1. Licencia libre de verdad (Apache-2.0) para código y pesos.
2. Español nativo con cifras publicadas de similitud de hablante.
3. Tiene los **dos niveles de ElevenLabs**: zero-shot (como IVC) y fine-tune de un hablante (como PVC), con scripts oficiales.
4. Se instala con pip, sin compilar nada (flash-attn es opcional).

## Uso

```bash
bash scripts/instalar_qwen3tts.sh                     # venv propio en third_party/qwen3-tts
export VOZCLON_REFERENCIA_HABLA=~/voz/ref_10s.wav     # tu voz hablando, en seco, 5-15 s
export VOZCLON_REFERENCIA_HABLA_TEXTO=~/voz/ref_10s.txt   # lo que dices en ese audio, exacto
python -m vozclon motores
python -m vozclon hablar "Hola, soy Nico y esta es mi voz clonada." --salida prueba.wav
```

Varias frases: el modelo se carga una sola vez (cada llamada aparte lo vuelve a cargar, ~3 min con la GPU de 4 GB):

```bash
python -m vozclon hablar "Nos vemos mañana." "Hoy les muestro mi proyecto." --salida-dir prueba/
python -m vozclon hablar --lineas frases.txt --salida-dir prueba/    # una frase por línea → 01.wav, 02.wav...
```

Consejos para la referencia: micrófono cerca, pieza sin eco, sin música, tono natural (el modelo copia también la energía y el ritmo). La transcripción exacta activa el modo ICL, que se parece bastante más que el x-vector solo.

Con poca VRAM: `export VOZCLON_TTS_MODELO=Qwen/Qwen3-TTS-12Hz-0.6B-Base`.

### Sin terminal: el estudio en el navegador

```bash
uvicorn vozclon.api:app --port 8000      # y abre http://localhost:8000/v2/estudio
```

1. **Tu voz de referencia:** graba con el micrófono (el medidor se pone verde entre 5 y 15 s) leyendo la frase que muestra, o sube un archivo. Corrige el texto si dijiste otra cosa: debe calzar exacto. La nota avisa si quedó corta o larga, baja, con pitidos, zumbido o recorte. Se guarda en `data/v2/estudio/` y, mientras exista, manda sobre `VOZCLON_REFERENCIA_HABLA` (botón *Borrar* para volver a la de las variables).
2. **Prueba frases:** una por línea, todas en una sola carga del modelo. Cada frase sale con reproductor, descarga en WAV y su nota: pitidos, zumbido, recorte y parecido con tu voz (Resemblyzer, si está instalado; la raya marca 0,75).
3. **Medir otro audio:** la misma nota para cualquier archivo, por ejemplo una exportación de otro programa.

El micrófono solo funciona en `localhost` o con https: desde otro equipo de la red, sube el archivo.

Rutas que usa: `GET/POST/DELETE /v2/referencia`, `GET /v2/referencia/audio`, `POST /v2/estudio/hablar`, `GET /v2/resultado/{trabajo}/{n}`, `POST /v2/calidad`.

### Nivel "Professional": fine-tune con tu voz

1. Graba 10-30 min de habla variada en clips de 1-15 s, cada uno con su `.txt` al lado (`frase_001.wav` + `frase_001.txt`). Puedes transcribir con Whisper y corregir a mano.
2. `python -m vozclon dataset-tts ~/voz/clips data/v2/tts --referencia ~/voz/ref_10s.wav` (genera `train_raw.jsonl`).
3. Entrena con los scripts oficiales:
   ```bash
   cd third_party/qwen3-tts/repo/finetuning
   PY=../../.venv/bin/python
   $PY prepare_data.py --device cuda:0 --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz \
       --input_jsonl ../../../../data/v2/tts/train_raw.jsonl --output_jsonl train_with_codes.jsonl
   $PY sft_12hz.py --init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base --output_model_path salida_niko \
       --train_jsonl train_with_codes.jsonl --batch_size 2 --lr 2e-5 --num_epochs 3 --speaker_name niko
   ```
4. `export VOZCLON_TTS_MODELO=$PWD/salida_niko/checkpoint-epoch-2 VOZCLON_TTS_HABLANTE=niko` y vuelve a `hablar`.

Elige el checkpoint con `calidad` sobre las mismas frases y escuchando, no por la época más alta.

## Medir en vez de adivinar

```bash
pip install -r requirements-calidad.txt   # Resemblyzer, para la similitud
python -m vozclon calidad v1_sovits.wav seedvc.wav qwen_zeroshot.wav qwen_finetune.wav \
    --referencia ~/voz/ref_10s.wav
```

Reporta por archivo: % de audio que es un **tono casi puro** (el pitido de la v1), **zumbidos** de frecuencia fija, **recorte**, y **similitud de hablante** (coseno de Resemblyzer; la misma persona suele dar > 0.75). Ordena de mejor a peor. Los umbrales son heurísticos y están probados con señales sintéticas (`tests/test_calidad.py`); la escucha a ciegas sigue decidiendo.

## Qué no se pudo verificar aquí

- No se corrió el modelo: el entorno de desarrollo no tiene GPU ni acceso a Hugging Face. El runner se probó contra la API real de `qwen-tts 0.1.1` (firmas leídas del paquete) con el modelo simulado.
- VRAM: no hay cifra oficial. Estimación: el 1.7B en bf16 entra en ~6-8 GB para inferencia; el 0.6B en menos. El fine-tune completo del 1.7B pide bastante más (~16 GB según la investigación anterior): con menos, usa el 0.6B.
- La calidad en tu voz real y en español chileno: se mide con `calidad` cuando corra en tu PC.
