# Diagnóstico de la v1 (So-VITS-SVC) e investigación de alternativas

_23-dic-2026. Revisión del código del repo + investigación web de fuentes actuales._

## 1. Resumen

La v1 no falló por "mala suerte": tenía **un entrenamiento demasiado corto, probablemente sin modelo base, y una inferencia que pedía notas fuera de tu rango**. El síntoma anotado en el README ("pitidos graves, se percibe la voz de fondo", checkpoint `G_epoch_270.pth`, "Thinking Out Loud") calza con eso. Además, el backend `/process` no podía correr de punta a punta.

So-VITS-SVC está archivado desde nov-2023. No conviene seguir invirtiéndole: la v2 usa **Seed-VC** (zero-shot, sin entrenar) y **Applio / RVC v2** (entrenado con tu voz), detrás de una API propia.

## 2. Por qué no funcionaba (con evidencia del repo)

| # | Causa | Evidencia | Peso |
|---|---|---|---|
| 1 | **Muy pocos pasos de entrenamiento** | `so-vits-svc/configs/config_optimized.json`: `epochs: 280`, `batch_size: 2`, `learning_rate: 8e-5`. La plantilla oficial (`configs_template/config_template.json`) trae `epochs: 10000`, `batch_size: 6`, `lr 1e-4`. Con batch 2 y un dataset pequeño, 280 épocas son unas decenas de miles de pasos con gradientes muy ruidosos. | Alto |
| 2 | **Probablemente sin modelo base G_0/D_0** | Ni el README, ni la guía, ni los scripts mencionan descargar `G_0.pth`/`D_0.pth` (el README oficial de so-vits-svc los marca como muy recomendados). La guía propia incluso aconseja "reiniciar el entrenamiento desde cero". No puedo confirmarlo porque `logs/` está fuera de git. | Alto |
| 3 | **El tono pedido estaba fuera de lo que el modelo vio** | La inferencia del README no transpone (`-t` por defecto 0) y convierte a Ed Sheeran (tenor, falsetes) con un dataset `data/mi_voz/niko` que, por el nombre, parece voz hablada. So-VITS condiciona directamente en F0: con notas que nunca vio, el decodificador no sabe qué hacer. | Alto (si el dataset era habla) |
| 4 | **Síntoma = vocoder NSF sin aprender** | El generador NSF-HiFiGAN parte de una excitación senoidal en la F0. Si el filtro aprendido es pobre (1 + 2), sale casi la senoidal pura: un tono que sigue la melodía con la voz "de fondo". Es exactamente lo anotado. _(Inferencia técnica, no cita de fuente.)_ | Explica el síntoma |
| 5 | **Preprocesado que deforma los datos** | El README manda pasar `clean_audio_pitching.py` por el dataset de entrenamiento. Ese script aplica paso bajo a 12 kHz y una "compresión" muestra a muestra (cambia el valor de cada muestra sobre 0.5), que en la práctica es distorsión por recorte suave: agrega armónicos falsos que el modelo aprende. Además, el paso bajo no puede quitar un zumbido **grave**. | Medio |
| 6 | Extractor de F0 `harvest` | README y guía usan `harvest`; el valor por defecto del propio `preprocess_hubert_f0.py` es `rmvpe`, más robusto en canto. | Bajo-medio |
| 7 | `train.py` modificado guarda `G_epoch_N.pth` | Al reanudar calcula `global_step` desde el nombre del archivo (queda ≈ N+1, no el paso real). Desordena logs/evaluación; no explica el pitido. | Bajo |
| 8 | `mel_fmin 40`, `mel_fmax 14000` | Distintos a los del modelo base (0 / 22050). Si se usó un base, el fine-tune parte con otra escala mel. | Bajo |

### El backend `/process` no podía funcionar

- Paso 3 llama a `backend/convert_audio.py`, que **no existe** en el repo.
- Paso 4 usa `so-vits-svc/configs/base.yaml` y `models/model.pth`, que no existen, y no pasa `-s niko` (el valor por defecto de `inference_main.py` es otro hablante).
- `backend/separate_vocals.py` **borra el instrumental** si no recibe `--keep_instrumental`, y `/process` no lo pasa: la mezcla del paso 5 falla.
- Guarda el archivo con el nombre que manda el cliente (`file.filename`) sin sanear.
- `backend/train_svc.py` apunta a `backend/so-vits-svc/preprocess.py`, que tampoco existe.

## 3. Investigación: qué usar hoy (fuentes leídas dic-2026)

### 3a. Conversión de voz cantada (tu caso: "que yo cante esta canción")

| Opción | Estado | Licencia | Datos | Notas |
|---|---|---|---|---|
| **Applio** (fork de RVC v2) | Activo pero en modo mantenimiento (solo seguridad/dependencias) | MIT | Entrenar: 15-45 min de tu voz (RVC pide ≥10 min) | Estándar de facto. F0 `rmvpe` por defecto (corrigió notas agudas >1 kHz en 3.6.5). CLI `core.py infer`. En la tabla de evaluación de Seed-VC, RVCv2 entrenado gana en calidad de audio y precisión de F0. |
| **Seed-VC** | Archivado en GitHub (nov-2025); PyPI 0.4.3 | GPL-3.0 (código); pesos sin licencia declarada | **Zero-shot**: 1-30 s de referencia. Fine-tune opcional desde 1 audio, ~100+ pasos | Modelo `seed-uvit-whisper-base` 44.1 kHz con `--f0-condition True`. Gana en similitud e inteligibilidad, pierde algo de calidad de audio frente a RVC. |
| **YingMusic-SVC** | Nuevo (dic-2025), basado en Seed-VC | Código MIT; **pesos sin licencia declarada** | Zero-shot | En su paper supera a Seed-VC en naturalidad (CMOS), misma similitud. Evaluación de los propios autores; VRAM alta según terceros. Candidato a probar. |
| Vevo2 (Amphion) | Mar-2026 | Pesos CC-BY-NC-ND | Zero-shot | Pesado, sin CLI, no comercial. Experimental. |
| DDSP-SVC | Activo | MIT | Entrenar, ~1000 clips | Ligero, sin benchmarks que superen a RVC. |
| so-vits-svc | **Archivado nov-2023** | AGPL-3.0 | — | Lo de la v1. No seguir. |

Fuentes: [Applio](https://github.com/IAHispano/Applio), [Applio releases](https://github.com/IAHispano/Applio/releases), [FAQ RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/wiki/FAQ-(Frequently-Asked-Questions)), [Seed-VC](https://github.com/Plachtaa/seed-vc), [Seed-VC EVAL](https://raw.githubusercontent.com/Plachtaa/seed-vc/51383ef/EVAL.md), [YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC) y [paper](https://arxiv.org/pdf/2512.04793), [Vevo2](https://huggingface.co/RMSnow/Vevo2), [DDSP-SVC](https://github.com/yxlllc/DDSP-SVC), [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc).

### 3b. Clonación de voz hablada en español (TTS: "que diga este texto con mi voz")

No era el objetivo de la v1, pero sale casi gratis con la misma API.

| Opción | Licencia pesos | Español | Datos | Notas |
|---|---|---|---|---|
| **Qwen3-TTS** 1.7B Base | Apache-2.0 | Sí | 3 s + transcripción; fine-tune de 1 hablante con 30-100 clips | Único con cifras publicadas en español en su paper: SIM 0.814, WER 1.13 (test del autor). `pip install qwen-tts`. Fine-tune ~16 GB. |
| **Chatterbox** Multilingual + pack es-MX/LatAm | MIT | Sí (finetune latino) | ~10 s | El más fácil de instalar. Marca de agua PerTh en todo audio. |
| **VoxCPM2** | Apache-2.0 | Sí | Clip corto; LoRA 5-50 clips (~20 GB) | ~8 GB inferencia, 48 kHz. |
| F5-TTS + F5-Spanish | No comercial | Sí, **con datos chilenos** | Segundos; fine-tune por Gradio | Bueno para uso personal en GPU modesta. |
| GPT-SoVITS | MIT | **No** | — | Excelente en zh/en/ja, sin fonemas en español. Descartado. |
| XTTS-v2 | Solo no comercial | Sí | 6 s | Superado por los anteriores. |

Fuentes: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) y [paper](https://arxiv.org/pdf/2601.15621v1), [Chatterbox](https://github.com/resemble-ai/chatterbox) y [es-MX/LatAm](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-es-mx-latam), [VoxCPM](https://github.com/OpenBMB/VoxCPM), [F5-Spanish](https://huggingface.co/jpgallegoar/F5-Spanish), [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS), [XTTS-v2](https://huggingface.co/coqui/XTTS-v2).

### 3c. Qué no pude verificar

Fechas exactas de último commit (sin acceso a la API de GitHub desde aquí), VRAM oficial de Applio/Seed-VC/YingMusic, licencia de los pesos de Seed-VC y YingMusic, y el contenido real de tu dataset `niko` y de `logs/niko` (no están en git).

## 4. Recomendación

1. **Hoy, sin entrenar:** Seed-VC con 20-30 s de tu voz **cantando** como referencia. Si suena bien, listo; si no, fine-tune corto de Seed-VC con tus clips.
2. **Calidad máxima:** Applio entrenado con 15-45 min de tu voz cantando, en seco, cubriendo graves y agudos, partiendo del preentrenado oficial y eligiendo el checkpoint **escuchando** un clip fijo.
3. **Comparar con números:** similitud de hablante + correlación de F0 + escucha a ciegas, en las mismas 3 canciones.
4. **Habla (opcional):** Qwen3-TTS zero-shot, comparado con Chatterbox LatAm.

Detalle de arquitectura y plan en `docs/PROPUESTA_V2.md`.
