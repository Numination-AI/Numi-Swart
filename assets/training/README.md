# Numi-Swart seed training data

- swart_coder_seed.jsonl: 16 ejemplos iniciales de acciones del agente Coder.
- swart_interaction_seed.jsonl: 16 ejemplos iniciales de conversación técnica.
- swart_capabilities_seed.jsonl: 86 ejemplos, uno por cada competencia del catálogo.
- SWART_SKILL_MAP.json: inventario estructurado de las 86 competencias y dependencias.
- Cada JSONL contiene messages; metadata identifica la competencia y se excluye de la pérdida.

Los 118 registros son semillas supervisadas pequeñas. No son un corpus de preentrenamiento lingüístico y no convierten pesos aleatorios en un asistente natural.

## Reglas de uso

1. Preentrena primero con archivos UTF-8 de texto plano, una línea por documento.
2. No uses los archivos swart_*_seed.jsonl para la etapa de preentrenamiento.
3. Ejecuta después SFT con el checkpoint anterior y conversaciones revisadas.
4. Conserva assets/evaluation/ fuera de todo comando de entrenamiento.
5. Usa solo datos que tengas derecho a utilizar; no incluyas secretos, credenciales, conversaciones privadas ni datos personales.

El entrenador usa mensajes anteriores como contexto y calcula pérdida sobre cada turno assistant. Separa train/validation por conversación. Estos ejemplos son semillas de cobertura, no una base de conocimiento completa ni una garantía de dominio.

Antes de entrenar un corpus externo, valida su codificación:

~~~bash
cargo run --release --example audit_corpus -- /ruta/al/corpus.txt
~~~

Consulta docs/FIRST_HARD_TRAINING.md, docs/TRAINING_CURRICULUM.md y docs/TRAIN_FROM_SCRATCH.md para preparar el preentrenamiento, el ajuste supervisado y la evaluación.
