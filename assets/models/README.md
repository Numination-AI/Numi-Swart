# Model weights

Model weights are intentionally not committed to this repository.

Keep large files in Hugging Face model storage or an external synced directory
(for example, a OneDrive folder). Set model.weights_dir in JSON configuration
to the local directory containing the files.

The first backend targets Safetensors. Never place access tokens, credentials,
or private datasets in this directory.
