# Numi-Swart: entrenamiento reproducible

## Qué ejecuta el entrenador

El ejemplo `train_from_scratch` carga por defecto los tres corpus versionados:
- `assets/training/swart_coder_seed.jsonl`;
- `assets/training/swart_interaction_seed.jsonl`;
- `assets/training/swart_capabilities_seed.jsonl`.

No es necesario concatenarlos manualmente. También puedes indicar varios archivos mediante `--dataset`.

Para JSONL con `messages`, cada mensaje `assistant` se convierte en un objetivo supervisado independiente: todos los mensajes anteriores (system, user, tool y assistant previos) son contexto y la pérdida se calcula sobre la respuesta assistant. Las etiquetas de `metadata` no se entrenan. Los archivos de texto plano conservan next-token training.

Los ejemplos se deduplican por contenido y se separan de forma determinista por conversación en train/validation. La validación no se utiliza para actualizar pesos. Las ventanas de entrenamiento se mezclan por época con una semilla reproducible. El checkpoint guarda `training_state.json` y `training_manifest.json` con métricas y archivos de entrada.

## Entrenamiento en Colab

Desde la raíz del repositorio:

```python
%cd /content/Numi-Swart
!git pull --ff-only origin main
!NUMI_TRAIN_STEPS=250 NUMI_CONTEXT_LENGTH=512 cargo run --release --features candle-engine --example train_from_scratch -- --output /content/numi-swart-skills
```

El comando anterior usa los tres corpus por defecto. Para elegir datasets manualmente:

```bash
cargo run --release --features candle-engine --example train_from_scratch -- \\
  --dataset assets/training/swart_coder_seed.jsonl \\
  --dataset assets/training/swart_interaction_seed.jsonl \\
  --dataset assets/training/swart_capabilities_seed.jsonl \\
  --output /content/numi-swart-skills \\
  --steps 1000 --context 1024 --hidden 128 --intermediate 512 --layers 4 --heads 4
```

## Variables y opciones

- `NUMI_TRAIN_STEPS` / `--steps`: actualizaciones AdamW.
- `NUMI_LEARNING_RATE` / `--learning-rate`: tasa de aprendizaje.
- `NUMI_CONTEXT_LENGTH` / `--context`: contexto máximo, limitado por la arquitectura (hasta 4096).
- `NUMI_HIDDEN_SIZE` / `--hidden`: dimensión oculta.
- `NUMI_INTERMEDIATE_SIZE` / `--intermediate`: dimensión feed-forward; al definir hidden por variable de entorno se usa 4x salvo que se indique esta opción.
- `NUMI_LAYERS` / `--layers`: bloques Transformer.
- `NUMI_HEADS` / `--heads`: cabezas de atención; hidden debe ser divisible entre heads.
- `NUMI_VALIDATION_PERCENT` / `--validation-percent`: reserva determinista (0–50%; predeterminado 10).
- `NUMI_SEED` / `--seed`: semilla de mezcla reproducible.
- `NUMI_RESUME_WEIGHTS=1` / `--resume-weights`: carga pesos existentes si la arquitectura coincide. Reinicia momentos AdamW.
- `--dataset FILE`: se puede repetir. Si no aparece, usa los tres corpus estándar del repositorio.
- `--output DIR`: carpeta de salida del checkpoint.

El entrenador actual usa CPU. No activa CUDA y no restaura momentos internos de AdamW. Un contexto mayor, más capas o más pasos incrementan el coste de memoria y tiempo.

## Archivos exportados

- `model.safetensors`: pesos.
- `config.json`: arquitectura.
- `byte_tokenizer.json`: tokenizador byte-level.
- `training_state.json`: pérdidas, validación, pasos y semilla.
- `training_manifest.json`: datasets, documentos y ventanas.

## Ejecutar el checkpoint

Conversación normal:

```bash
cargo run --release --features candle-engine --example chat_scratch -- /content/numi-swart-skills "Explica qué es una API REST"
```

Usar el runtime Coder sobre un workspace local:

```bash
cargo run --release --features candle-engine --example coder_scratch -- /content/numi-swart-skills ./mi-proyecto "Revisa los errores del proyecto"
```

El ejemplo Coder usa límites pequeños para adaptarse al contexto del prototipo y no autoriza validaciones Cargo automáticamente. Para que el runtime ejecute una validación, debe añadirse la aprobación explícita en la integración que construya `CoderRequest`.

## Evaluación

La pérdida de entrenamiento y validación permite detectar sobreajuste básico; no mide por sí sola que el modelo sepa programar. Mantén pruebas separadas por competencia y revisa las respuestas en prompts no vistos. No añadas las respuestas del conjunto de evaluación al entrenamiento.

## Límites

El Transformer scratch sigue siendo un prototipo pequeño, inicializado desde cero y con tokenizador de bytes de 259 tokens. Los 118 ejemplos incluidos son una semilla de cobertura, no un corpus de preentrenamiento suficiente para dominar 86 competencias. El entrenamiento desde cero con tan pocos ejemplos no produce conocimientos generales comparables a un modelo preentrenado. El siguiente salto requiere corpus grandes y autorizados, tokenizer entrenado, arquitectura escalable y entrenamiento GPU real.
