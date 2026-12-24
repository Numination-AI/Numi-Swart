# Fuentes de ajuste supervisado bilingüe (SFT)

## Decisión

El SFT debe ir después del preentrenamiento español/inglés y usar conversaciones reales de calidad razonable. No se mezclan estos registros con los archivos de texto bruto. No se rellena un objetivo de tamaño con ejemplos repetidos.

Fuentes candidatas con fichas y esquemas inspeccionados:

| Fuente | Volumen publicado | Idiomas | Licencia indicada | Decisión |
|---|---:|---|---|---|
| [Aya Dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 202.362 train + 1.750 test | 65, incluidos inglés y español | Apache-2.0 | Fuente principal candidata; filtrar idioma y campos. |
| [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | 84.437 train + 4.401 validation (mensajes, no diálogos) | 35, incluidos inglés y español | Apache-2.0 | Fuente conversacional humana; reconstruir árboles con revisión. |
| [SFT-General-Spanish-50K](https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K) | 50.413 registros | Español | CC BY 4.0 | Complemento opcional; ejemplos inspeccionados muestran plantillas repetitivas. No usar como señal principal de naturalidad. |
| [ALIA-2606-SFT](https://huggingface.co/datasets/BSC-LT/ALIA-2606-SFT) | 713.619 conversaciones | Español, inglés, catalán, euskera y gallego | La ficha publica CC BY 4.0 | No incorporar todo el conjunto a ciegas: mezcla procedencias y algunas fuentes listadas tienen licencias distintas o más restrictivas. Filtrar por `dataset_name` y licencia de origen. |

Los números son el volumen completo publicado por cada ficha, no el número de ejemplos bilingües ni una estimación de los ejemplos que sobrevivirán a los filtros.

## Reglas de preparación

### Aya

- Cargar solo `CohereLabs/aya_dataset`, configuración `default`, split `train`.
- Filtrar `language_code` a `eng` o `spa`; no asumir el balance de idiomas.
- Convertir `inputs` y `targets` a mensajes `user` y `assistant`.
- No cargar la configuración `demographics`; excluir `user_id` del corpus final.
- Rechazar entradas vacías, demasiado largas, duplicadas, con U+FFFD o señales de PII.
- La ficha advierte que aún puede existir toxicidad, desajuste de idioma o etiquetado incorrecto; revisar muestras y aplicar filtros adicionales.

### OASST1

- Cargar solo split `train`; mantener `validation` apartado para evaluación.
- Usar `lang` en `en` y `es`, `tree_state=ready_for_export`, `deleted=false`, `review_result=true`, `review_count>=3`.
- Reconstruir conversaciones mediante `message_tree_id` y `parent_id`; no concatenar filas adyacentes.
- En respuestas assistant, preferir `rank=0`; no incluir ramas alternativas como si fueran una misma conversación.
- Aplicar las etiquetas de revisión de PII, spam, odio, contenido sexual, amenaza y calidad; no conservar campos identificativos como `user_id`.
- La ficha distingue contenido sintético de contenido humano mediante `synthetic`; conservar esa procedencia y permitir excluir lo sintético en una primera versión.

### SFT-General-Spanish-50K

- Usar solo split `train`; reservar `validation` y `test`.
- Conservar atribución CC BY 4.0 y metadatos de procedencia.
- Reducir peso o excluir ejemplos con respuestas estructuralmente repetitivas.
- La puntuación de calidad declarada se calcula mediante una rúbrica automatizada y no equivale a evaluación humana independiente.

### ALIA-2606-SFT

- No tratar la licencia general de la ficha como autorización para borrar la procedencia por fila.
- Excluir fuentes no comerciales, ND, licencias incompatibles o etiquetas de origen no verificables.
- No mezclar idiomas distintos de inglés y español en el primer modelo bilingüe.
- Conservar `dataset_name`, `task`, `lang` y atribuciones en el manifiesto.

## Formato final de entrenamiento

Una línea JSONL por conversación:

```json
{"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"... pregunta ..."},{"role":"assistant","content":"... respuesta ..."}],"language":"es","source":"aya_dataset"}
```

El entrenador debe calcular la pérdida solo sobre tokens de `assistant`; los mensajes `system` y `user` aportan contexto y no son objetivos. El corpus de validación debe permanecer fuera del entrenamiento.

## Pendiente técnico

El flujo Colab publicado actualmente produce el checkpoint de **preentrenamiento bilingüe**. No ejecuta todavía SFT streaming ni debe marcar el modelo como conversacionalmente listo. La siguiente etapa debe añadir un entrenador SFT por streaming, métricas por idioma y validación reservada antes de habilitar el guard de chat.
