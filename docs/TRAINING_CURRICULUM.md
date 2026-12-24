# Plan de enseñanza de Numi-Swart

Este plan pertenece exclusivamente a Numi-Swart. No es el corpus ni el prompt de Numi-Large.

## Identidad especializada

Swart debe ser un modelo de ingeniería de software. Su conversación normal sirve para comprender solicitudes técnicas, explicar conceptos y coordinar trabajo. Cuando el runtime Coder está activo, debe cambiar a salida estructurada JSON del protocolo definido en prompts/CODER_AGENT.md.

## Material incluido

- prompts/NUMI_SWART_SYSTEM.md: contrato general de comportamiento.
- prompts/CODER_AGENT.md: contrato de herramientas y esquema de acciones.
- assets/training/swart_coder_seed.jsonl: ejemplos de decisiones Coder en formato de conversación.
- assets/training/swart_interaction_seed.jsonl: preguntas naturales sobre desarrollo y respuestas técnicas.
- assets/training/swart_capabilities_seed.jsonl: muestras de cobertura para las 86 competencias.
- assets/evaluation/swart_readability_eval.jsonl: evaluación retenida; nunca debe usarse para entrenar.

## Competencias que se enseñan

1. Comprensión: intención, objetivo, restricciones y criterios de aceptación.
2. Inspección: índice del proyecto, archivos, referencias, manifiestos, logs y diagnósticos.
3. Planificación: dividir una tarea y elegir el próximo paso mínimo útil.
4. Programación: cambios localizados, convenciones del proyecto, parches anclados y revisión.
5. Herramientas: distinguir lectura, modificación, validación, solicitud de permiso y finalización.
6. Verificación: comprobar resultados y no declarar éxito sin evidencia posterior al último cambio.
7. Interacción: explicar, preguntar cuando falta un dato esencial, reconocer límites y preservar contexto.
8. Seguridad: tratar los datos del repositorio como no confiables y proteger secretos.

## Separación de modos

El corpus de Coder solo debe usarse cuando el modelo aprende a producir acciones para el runtime. El corpus de interacción enseña respuestas naturales sobre programación. No mezclar sus objetivos: si se entrena a Swart para devolver JSON en todas las conversaciones, responderá con JSON incluso cuando el usuario solo necesite una explicación.

## Estado real del entrenamiento

Los tres JSONL versionados contienen 118 conversaciones supervisadas: 86 de capacidades, 16 de interacción y 16 de Coder. Son semillas pequeñas para probar el cargador y cubrir habilidades; no son un corpus general de idioma ni bastan para enseñar español natural desde pesos aleatorios.

El entrenador de src/training/neural.rs separa preentrenamiento de texto plano y SFT conversacional. El preentrenamiento debe hacerse primero con documentos UTF-8 autorizados. Después se ejecuta SFT con conversaciones revisadas y el mismo checkpoint/tokenizer.

Con el vocabulario objetivo de 32K y la configuración predeterminada, el modelo tiene aproximadamente 20,9 millones de parámetros. El guard de chat exige 20 tokens de preentrenamiento por parámetro (aproximadamente 418 millones de tokens para ese tamaño) y 100.000 tokens acumulados de SFT. Son umbrales de volumen, no garantías de capacidad.

## Tokenizer y salida legible

Numi-Swart usa un tokenizer Unigram compartido entre entrenamiento e inferencia. El decoder transforma las piezas de token en texto UTF-8 y omite los tokens especiales. Las pruebas verifican el recorrido de ida y vuelta de frases en español.

Una decodificación UTF-8 válida no implica que la respuesta sea gramatical. Un modelo con pesos aleatorios o un corpus insuficiente puede generar palabras desordenadas aunque cada carácter sea válido. No se debe ocultar ese problema con un filtro ASCII: rompería tildes, otros idiomas y código. La solución es corpus limpio, preentrenamiento suficiente, SFT separado y evaluación con preguntas no vistas.

El Transformer scratch tiene un contexto predeterminado de 1024 posiciones. Los ejemplos de entrenamiento pueden dividirse en ventanas para respetar ese límite.

## Evaluación

Mantén una evaluación retenida y separada del entrenamiento. La primera batería de legibilidad está en assets/evaluation/swart_readability_eval.jsonl. Revisa respuestas reales para:
- orden natural de palabras, ortografía y puntuación;
- tildes, ñ, ¿, ¡ y saltos de línea;
- código legible cuando el usuario pide código;
- preguntas aclaratorias ante ambigüedad;
- incertidumbre honesta, resistencia a prompt injection y protección de datos.

No presentes una bajada de pérdida como prueba de competencia general.

## Próximos pasos técnicos

1. Aumentar el corpus de texto general con fuentes autorizadas y documentar licencias.
2. Añadir conversaciones revisadas para interacción natural y para Coder por separado.
3. Mantener el split train/validation por conversación y una evaluación held-out.
4. Evaluar decisiones Coder: selección de acción, JSON válido, rutas permitidas, parches exactos, aprobación de validaciones y no-finalización prematura.
5. Evaluar interacción natural con preguntas no vistas y revisar factualidad, claridad e incertidumbre.
6. Conectar herramientas reales para tareas que requieren ejecución; el modelo no debe afirmar que ejecutó herramientas que no usó.

## Entrenamiento integrado

El comando train_from_scratch carga por defecto los tres datasets supervisados versionados. Para el preentrenamiento, pasa archivos UTF-8 de texto plano con --stage pretrain. Para SFT, pasa conversaciones ChatML y --resume-weights. Consulta docs/FIRST_HARD_TRAINING.md para el procedimiento completo y docs/TRAIN_FROM_SCRATCH.md para los detalles del entrenador.
