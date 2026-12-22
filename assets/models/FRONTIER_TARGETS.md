# Frontier capability references

This file records publicly described capabilities to use as evaluation targets
for Numi-Swart. It does not claim access to proprietary weights, hidden model
internals, or private training recipes.

Checked: 2026-12-22.

## GPT-6.3 Astra

OpenAI's public description says Astra can directly perceive motion and sound,
relating speech, audio, and actions rather than relying only on transcripts or
isolated still frames. The release also describes stronger engineering and
long-running task performance.

Numi-Swart design targets inspired by those public capabilities:

- Timestamped video frames and synchronized audio in one input envelope.
- Temporal event output with references to the observations that support it.
- Explicit separation of observed facts, uncertain interpretations, and unknowns.
- A backend interface so an actual Hugging Face multimodal checkpoint can
  implement perception without coupling the Brain to a particular model.

Public reference:
https://openai.com/index/introducing-gpt-6-3-astra/

## Claude Opus 5.6

Anthropic announced Opus 5.6 on 2026-12-21. Its public release describes gains
in vision and spatial awareness, dense charts and documents, simulations,
visualizations, front-end work, 3D models, and longer engineering tasks. The
Claude Platform publishes the model identifier claude-opus-5-6.

Numi-Swart design targets:

- Normalized image regions and object observations.
- A typed spatial-relation graph (left/right, above/below, inside/overlaps,
  in-front/behind, near/touching).
- Typed document, table, chart, diagram, and interface observations.
- Validation of confidence values, bounding boxes, and evidence references
  before observations reach the Brain.

Public references:
https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6
https://platform.claude.com/docs/en/models/opus-5-6/overview

## Claude Opus 5.5

Anthropic announced Opus 5.5 on 2026-09-22. It is the preceding Opus release
and a useful comparison baseline for the 5.6 capability improvements.

Public reference:
https://claude.com/changelog/claude-opus-5-5

## Runtime vision model: Qwen3-VL-8B-Instruct

Qwen3-VL-8B-Instruct is an actual open-weight vision-language model repository
on Hugging Face with the image-text-to-text task and a live Inference Provider.
The current default runtime provider is parasail.

Model:
https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct

The model can produce semantic visual descriptions, objects, text regions,
interface elements, and spatial observations. This is an external hosted
inference call, not a local Numi-Swart neural visual encoder. Set HF_TOKEN
with Inference Providers permission and optionally override the provider/model
using NUMI_VISION_MODEL.

## Model availability boundary

Opus 5.6/5.5 and GPT Astra are proprietary hosted models, not Hugging Face
weight repositories that this project can download as its own checkpoints.
They are capability references and evaluation baselines only. Qwen3-VL is the
currently selected, actually available Hugging Face vision-language model.
Do not set model.repository to a Claude or Astra model name and do not report
those reference models as loaded Numi-Swart backends.

## Current implementation status

Numi-Swart perception is local-only. Image and screen inputs are decoded
in-process and return measured dimensions, RGB statistics, dominant colors,
brightness, contrast, and a spatial color grid.

The perception router accepts locally loaded Rust model implementations for
each modality. A model loads its weights from disk and registers in-process.
There is no hosted inference client, remote API fallback, credential, or
automatic model download.

Object detection, semantic OCR, chart/table understanding, speech recognition,
acoustic-event classification, full video decoding, and complete local
multimodal neural encoders still require their corresponding local model
implementations. Until a model is loaded, unsupported modalities fail clearly
instead of sending user content to a remote service or pretending pixel
statistics are semantic understanding.
