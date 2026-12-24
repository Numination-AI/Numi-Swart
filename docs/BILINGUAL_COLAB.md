# Entrenamiento bilingüe en Google Colab

## Alcance

Este flujo realiza **preentrenamiento** de un único Transformer Numi-Swart inicializado desde cero. Usa un Unigram compartido de 32K y alterna documentos ingleses y españoles. No utiliza un modelo externo como base.

El preentrenamiento no basta para garantizar una conversación natural. El SFT bilingüe es una fase distinta y requiere un corpus conversacional revisado por idioma y por licencia. Este script no crea ni simula datos SFT. Las fuentes candidatas y sus filtros están documentados en [SFT_DATASETS.md](SFT_DATASETS.md).

## Fuentes

- Inglés: `HuggingFaceFW/fineweb`, configuración `sample-10BT`, streaming.
- Español: `epfml/FineWeb2-HQ-Plus`, configuración `spa_Latn`, streaming y filtros adicionales por idioma y calidad.

Ambas fichas publican ODC-By 1.0 y remiten a términos de Common Crawl. FineWeb2 advierte que el material web puede contener datos personales. Los filtros de correo/IP del script son heurísticos y no constituyen una garantía completa de anonimización.

## Ejecutar

En Colab, selecciona un runtime GPU y ejecuta esta única celda:

```python
import os, subprocess, sys

from google.colab import drive
if not os.path.isdir("/content/drive/MyDrive"):
    drive.mount("/content/drive")

repo = "/content/Numi-Swart"
if not os.path.isdir(repo):
    subprocess.run(["git", "clone", "https://github.com/Numination-AI/Numi-Swart.git", repo], check=True)
else:
    subprocess.run(["git", "-C", repo, "pull", "--ff-only", "origin", "main"], check=True)

os.chdir(repo)
os.environ["NUMI_SHUFFLE_BUFFER"] = "128"
os.environ["NUMI_TOKENIZER_SAMPLE_MB"] = "4"
os.environ["NUMI_CONTEXT"] = "512"
os.environ["CARGO_BUILD_JOBS"] = "1"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
subprocess.run([sys.executable, "-u", "scripts/colab_bilingual.py"], check=True)
```

La celda monta Drive, obtiene main, instala Rust estable si no está instalado, prepara los dos corpus por streaming, compila Candle con CUDA, entrena y valida los archivos del checkpoint.

## Almacenamiento

- Corpus temporal por defecto: `/content/numi-swart-corpus/`.
- Checkpoint persistente: `/content/drive/MyDrive/Numi-Swart/checkpoint/`.
- Para conservar los 10 GiB de corpus entre reinicios completos de Colab, configura `NUMI_CORPUS_DIR=/content/drive/MyDrive/Numi-Swart/corpora` antes de ejecutar el script; requiere al menos ese espacio libre en Drive.
- Metadatos del origen: `/content/drive/MyDrive/Numi-Swart/corpus_manifest.json`.

Cada corpus tiene un objetivo de 5 GiB de texto útil. Los archivos parciales registran un estado y pueden continuar tras una interrupción del proceso mientras el directorio siga disponible. El almacenamiento predeterminado en `/content` desaparece al reiniciar el runtime; para persistir los corpus entre sesiones, usa `NUMI_CORPUS_DIR` en Drive. La continuación exige el mismo dataset, semilla y configuración. La reanudación del entrenamiento carga pesos y contadores, vuelve a recorrer las ventanas ya consumidas para recuperar el punto del corpus y continúa en la siguiente ventana. Este recorrido de recuperación requiere tiempo adicional; los momentos internos de AdamW se reinician.

## Control de entrenamiento

Valores predeterminados: contexto 512, 50.000 actualizaciones por sesión y checkpoint cada 1000 actualizaciones. Se pueden cambiar antes de ejecutar:

```python
import os
os.environ["NUMI_CORPUS_GB"] = "5"
os.environ["NUMI_MAX_SCAN"] = "15000000"
os.environ["NUMI_STEPS"] = "50000"
os.environ["NUMI_CHECKPOINT_EVERY"] = "1000"
os.environ["NUMI_CONTEXT"] = "512"
```

El objetivo de descarga no significa que se entrenen los 10 GiB en una sesión. El tiempo disponible de Colab, el throughput de la GPU y el tamaño real de los documentos determinan cuánto se procesa por sesión.

## Archivos resultantes

`model.safetensors`, `config.json`, `tokenizer.json`, `training_state.json` y `training_manifest.json`.

No subas pesos a Hugging Face ni marques el modelo como chat-ready hasta completar SFT bilingüe y pruebas separadas en español e inglés.
