# Numi-Swart: entrenamiento desde cero

Numi-Swart se inicializa con pesos aleatorios. No descarga ni carga un modelo base. El flujo correcto tiene dos etapas diferentes: preentrenamiento autoregresivo con texto general y ajuste supervisado con conversaciones.

## 1. Preparar el corpus

El preentrenamiento acepta archivos de texto UTF-8, una línea por fragmento o documento. Se pueden pasar varios archivos. Usa datos que tengas derecho a utilizar y conserva sus licencias y atribuciones.

No uses los archivos de semilla swart_*_seed.jsonl como corpus de preentrenamiento: son ejemplos supervisados de capacidades y conversaciones, no texto general suficiente para aprender un idioma.

## 2. Preentrenar desde pesos aleatorios

En Colab, primero compila con CUDA. La instalación del toolkit y el driver CUDA debe corresponder al runtime de Colab:

```bash
%cd /content/Numi-Swart
!git pull --ff-only origin main
!cargo run --release --features "candle-engine cuda" --example train_from_scratch -- \\
  --stage pretrain \\
  --dataset /content/corpus/espanol_01.txt \\
  --dataset /content/corpus/codigo_01.txt \\
  --output /content/numi-swart-skills \\
  --vocab-size 32000 \\
  --steps 100000 \\
  --context 1024 \\
  --hidden 256 \\
  --intermediate 1024 \\
  --layers 4 \\
  --heads 8
```

Puedes seleccionar el dispositivo explícitamente con NUMI_DEVICE=cuda; auto intenta CUDA y recurre a CPU si el binario se compiló sin soporte CUDA o no encuentra GPU. En la configuración predeterminada se intenta usar una GPU solo cuando se compiló la feature cuda.

El vocabulario Unigram se entrena a partir del split de entrenamiento y se guarda como tokenizer.json. Ese mismo archivo es obligatorio para seguir entrenando o generar texto. El número de pasos no reemplaza el volumen del corpus: para esta arquitectura, la referencia de entrenamiento es del orden de cientos de millones de tokens, no unos cientos de ejemplos.

## 3. Ajustar con conversaciones

El ajuste supervisado solo se permite si ya existe un checkpoint de preentrenamiento completo. Se conserva el mismo tokenizador y la misma arquitectura:

```bash
!cargo run --release --features "candle-engine cuda" --example train_from_scratch -- \\
  --stage sft \\
  --dataset assets/training/conversations.jsonl \\
  --output /content/numi-swart-skills \\
  --resume-weights \\
  --steps 10000
```

Los registros ChatML entrenan cada respuesta del asistente usando los mensajes anteriores como contexto. La pérdida no se calcula sobre los turnos del usuario ni sobre las etiquetas de metadata.

Para el ajuste supervisado, añade corpus conversacional real, variado y revisado. Los 118 ejemplos de semilla del repositorio sirven para probar el cargador y cubrir habilidades, no para convertir pesos aleatorios en un asistente natural.

## 4. Ejecutar

```bash
!NUMI_DEVICE=cuda cargo run --release --features "candle-engine cuda" --example chat_scratch -- \\
  /content/numi-swart-skills \\
  "Explícame cómo funcionan las APIs REST"
```

La generación usa temperatura y top-k, configurables con NUMI_TEMPERATURE y NUMI_TOP_K. El runtime valida que el checkpoint tenga etapas de preentrenamiento y SFT y un volumen mínimo de entrenamiento relacionado con el tamaño del modelo. Esa validación evita probar checkpoints claramente incompletos; no garantiza calidad ni sustituye la evaluación.

Para inspeccionar experimentalmente un checkpoint inmaduro se puede establecer NUMI_ALLOW_UNDERTRAINED=1. No es una opción de producción.

## 5. Checkpoint y métricas

- model.safetensors: pesos del Transformer entrenado desde cero.
- config.json: dimensiones y los IDs del vocabulario.
- tokenizer.json: tokenizador Unigram entrenado.
- training_state.json: pérdidas, ventanas, pasos, parámetros, tokens acumulados de preentrenamiento y SFT.
- training_manifest.json: archivos y métricas del split utilizado en la etapa actual.

Al usar --resume-weights, Numi-Swart recupera arquitectura, tokenizador y pesos del checkpoint; los parámetros de arquitectura pasados por CLI no sustituyen los guardados. Los estados internos de AdamW todavía se reinician.

## Límites reales

Esta implementación corrige la incoherencia entre el tokenizador de entrenamiento e inferencia, evita la decodificación de bytes UTF-8 inválidos, separa preentrenamiento de SFT, y habilita Candle CUDA. No puede fabricar fluidez con el corpus de semilla. Un modelo inicializado desde cero necesita un corpus grande y autorizado, entrenamiento GPU sostenido, ajuste conversacional y evaluación sobre preguntas no vistas. La relación tokens/parámetros del guard es una referencia de volumen, no una garantía de que el modelo ya responda bien.
