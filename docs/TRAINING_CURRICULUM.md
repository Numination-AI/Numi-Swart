# Plan de enseñanza de Numi-Swart

Este plan pertenece exclusivamente a Numi-Swart. No es el corpus ni el prompt de Numi-Large.

## Identidad especializada
Swart debe ser un modelo de ingeniería de software. Su conversación normal sirve para comprender solicitudes técnicas, explicar conceptos y coordinar trabajo. Cuando el runtime Coder está activo, debe cambiar a salida estructurada JSON del protocolo definido en `prompts/CODER_AGENT.md`.

## Material incluido
- `prompts/NUMI_SWART_SYSTEM.md`: contrato general de comportamiento.
- `prompts/CODER_AGENT.md`: contrato de herramientas y esquema de acciones.
- `assets/training/swart_coder_seed.jsonl`: ejemplos de decisiones Coder en formato de conversación.
- `assets/training/swart_interaction_seed.jsonl`: preguntas naturales sobre desarrollo y respuestas técnicas.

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

## Limitaciones del entrenador actual
El entrenador en `src/training/neural.rs` usa los mensajes anteriores como contexto y calcula next-token loss sobre cada turno assistant, incluido el uso de herramientas. Los archivos de texto plano mantienen next-token training sobre todo su contenido. Incluye split determinista train/validation por conversación, deduplicación, mezcla de ventanas y métricas separadas; todavía no tiene batching eficiente, packing de secuencias, scheduler ni estado persistente de AdamW.

El Transformer scratch usa vocabulario por bytes y un contexto predeterminado de 256 posiciones. Las conversaciones largas se dividen en ventanas conservando el sufijo del prompt y el historial reciente de la respuesta. No se debe presentar una bajada de pérdida sobre este corpus como prueba de competencia general.

## Próximos pasos técnicos
1. Implementar loss masking: entrenar el objetivo de respuesta assistant, conservando system/user como contexto.
2. Añadir empaquetado de secuencias y truncado que preserve la pregunta y el comienzo de la respuesta.
3. Separar conjuntos train/validation por escenarios, no por líneas duplicadas.
4. Añadir más ejemplos reales anonimizados de Rust, Flutter/Dart, TypeScript, Python, SQL y lectura de logs; el validador debe coincidir con el lenguaje del proyecto.
5. Evaluar decisiones Coder: selección de acción, JSON válido, rutas permitidas, parches exactos, aprobación de validaciones y no-finalización prematura.
6. Evaluar interacción natural con preguntas no vistas y revisar factualidad, claridad e incertidumbre.
7. Mantener un conjunto de evaluación secreto/held-out que nunca se copie al entrenamiento.

## Entrenamiento integrado\nEl comando `train_from_scratch` carga por defecto los tres datasets versionados, sin concatenación manual. También permite repetir `--dataset` para más corpus. La documentación completa está en `docs/TRAIN_FROM_SCRATCH.md`.\n\n## Uso actual
Para inspeccionar el corpus:
```bash
wc -l assets/training/swart_coder_seed.jsonl
wc -l assets/training/swart_interaction_seed.jsonl
```

No ejecutar todavía un entrenamiento largo con el modelo scratch diminuto y llamar al resultado un modelo Coder competente. Primero hay que mejorar la función objetivo y la capacidad del modelo.

## Ampliación a 86 competencias
El catálogo completo y sus dependencias se documentan en `docs/SKILL_CATALOG.md` y `assets/training/SWART_SKILL_MAP.json`. El corpus `swart_capabilities_seed.jsonl` contiene una muestra por competencia, desde Python y Rust hasta matemáticas, conversación y conocimiento general. Es una semilla de cobertura, no evidencia de dominio. Mantén una evaluación independiente por competencia y conecta herramientas reales para tareas que requieren ejecución.
