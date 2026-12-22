# Numi-Swart seed training data

- `swart_coder_seed.jsonl`: 16 ejemplos iniciales de acciones del agente Coder.
- `swart_interaction_seed.jsonl`: 16 ejemplos iniciales de conversación técnica.
- `swart_capabilities_seed.jsonl`: 86 ejemplos, uno por cada competencia del catálogo.
- `SWART_SKILL_MAP.json`: inventario estructurado de las 86 competencias y dependencias.
- Cada JSONL contiene `messages`; metadata identifica la competencia y se excluye de la pérdida.

El trainer usa mensajes anteriores como contexto y calcula pérdida sobre cada turno assistant; separa train/validation por conversación. Estos ejemplos son semillas pequeñas, no una base de conocimiento completa ni una garantía de dominio.

Consulta `docs/SKILL_CATALOG.md` y `docs/TRAINING_CURRICULUM.md`. Antes de afirmar que una competencia está aprendida, amplía los ejemplos, crea una evaluación separada y verifica resultados reales.

No incluyas secretos, tokens, datos personales, código propietario sin autorización ni respuestas del conjunto de evaluación retenido.