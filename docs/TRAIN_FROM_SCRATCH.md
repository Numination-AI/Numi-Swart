# Numi-Swart: entrenamiento desde cero

## Estado del prototipo

Numi-Swart puede inicializar y entrenar un decoder-only Transformer pequeño sin
descargar pesos base. El motor usa Candle, embeddings de tokens y posiciones,
atención causal multi-cabeza, bloques feed-forward, LayerNorm, pérdida
cross-entropy de siguiente token y AdamW.

La primera versión emplea un tokenizador de bytes UTF-8 propio:
- token 0: BOS;
- token 1: EOS;
- token 2: PAD reservado;
- tokens 3..258: bytes UTF-8.

Esto evita depender de un vocabulario preentrenado. No es todavía el Unigram
tokenizer habitual del runtime anterior, así que este checkpoint usa
`ScratchByteEngine` y no se carga con `CandleLlamaEngine`.

## Generar datos y entrenar en Colab

Desde la raíz del repositorio:

```bash
cargo run --release --example train_closed_curve -- /content/closed_curve_training.jsonl
NUMI_TRAIN_STEPS=100 cargo run --release --features candle-engine \
  --example train_from_scratch -- /content/closed_curve_training.jsonl /content/numi-scratch
```

Para JSONL con `messages`, los mensajes anteriores a la última respuesta
assistant se usan como contexto y la pérdida se calcula solo sobre esa respuesta.
El objeto `metadata` se ignora. Los archivos de texto plano siguen usando
predicción de siguiente token sobre todo el texto de cada línea.

Variables disponibles:
- `NUMI_TRAIN_STEPS`: actualizaciones AdamW (predeterminado: 100).
- `NUMI_LEARNING_RATE`: tasa de aprendizaje (predeterminado: 0.0003).
- `NUMI_CONTEXT_LENGTH`: longitud de contexto (predeterminado: 256).
- `NUMI_HIDDEN_SIZE`: dimensión oculta (predeterminado: 64).
- `NUMI_LAYERS`: bloques Transformer (predeterminado: 2).
- `NUMI_RESUME_WEIGHTS=1`: carga pesos existentes si la configuración coincide.

El objetivo para ChatML es assistant-only: system y user condicionan la respuesta,
pero no reciben pérdida. Los ejemplos largos se dividen en ventanas; para que
la pregunta siga disponible, el entrenador conserva el sufijo del contexto y
continúa usando tokens anteriores de la respuesta al abrir ventanas posteriores.

El entrenador actual usa CPU. No activa CUDA y no restaura los momentos internos
de AdamW al reanudar: carga los pesos y reinicia el optimizador.

## Archivos del checkpoint

- `model.safetensors`: pesos aprendidos desde inicialización aleatoria.
- `config.json`: dimensiones y arquitectura del modelo scratch.
- `byte_tokenizer.json`: definición del tokenizador de bytes.
- `training_state.json`: pasos y pérdidas de evaluación.

Solo se exporta Safetensors. No se genera `pytorch_model.bin`, porque ese
formato no lo consume el runtime Rust actual.

## Examen de la tienda

Después del entrenamiento:

```bash
cargo run --release --features candle-engine \
  --example examine_store_scratch -- /content/numi-scratch
```

El examen de 12 casos sigue siendo un conjunto de evaluación separado. El corpus general de 86 competencias se encuentra en `assets/training/swart_capabilities_seed.jsonl` y su catálogo en `docs/SKILL_CATALOG.md`. No se
deben añadir sus respuestas esperadas al JSONL de entrenamiento. Para enseñar
decisiones de tienda hacen falta escenarios de entrenamiento distintos y más
numerosos; el dataset de carros solo enseña el dominio sintético de los replays.

## Límites importantes

Este es un prototipo de investigación, no un modelo de programación general ni
un agente con capacidades humanas. Los ejemplos de carros son pocos y
específicos: entrenar solo con ellos hará que el modelo sobreajuste ese dominio.
La pérdida menor indica que predice mejor los datos suministrados, no que haya
adquirido comprensión general, juicio moral o fiabilidad en una tienda real.
Para escalar se necesitan corpus extensos y autorizados, evaluación held-out,
entrenamiento acelerado por GPU, checkpoint de estado del optimizador y un
tokenizador Unigram entrenado con el corpus.
