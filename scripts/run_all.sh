#!/usr/bin/env bash
# Full pipeline: download -> preprocess -> train/evaluate all models -> figures & tables.
# Runtime on a 4-core CPU laptop: ~1 h (most of it the classifiers).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/train_pca.py
python scripts/train_autoencoder.py --window 1 --latent 16
python scripts/train_autoencoder.py --window 10 --latent 32
python scripts/train_classifier.py --arch cnn
python scripts/train_classifier.py --arch lstm
python scripts/train_soft_sensor.py
python scripts/make_report.py
