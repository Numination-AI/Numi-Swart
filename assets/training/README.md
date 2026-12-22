# Numi-Swart seed training data

- `swart_coder_seed.jsonl`: ejemplos de decisiones del agente Coder. La respuesta assistant es un objeto JSON serializado.
- `swart_interaction_seed.jsonl`: conversación normal de asistencia técnica. La respuesta assistant es lenguaje natural.
- Cada línea es un objeto JSON con `messages`, compatible con el lector de datos actual.

Estos ejemplos son un primer conjunto de enseñanza, no un dataset grande ni una garantía de rendimiento. Mantén train y evaluación separados. Consulta `docs/TRAINING_CURRICULUM.md` antes de entrenar: en JSONL ChatML el trainer usa system/user como contexto y calcula la pérdida solo sobre la última respuesta assistant.

No añadas secretos, tokens, datos personales, código propietario sin autorización ni respuestas del conjunto de evaluación retenido.