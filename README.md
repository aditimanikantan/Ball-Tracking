# Ball Tracking

A TensorFlow 1.x ball tracking project that trains a YOLO-style CNN and an RNN to predict ball locations in synthetic video frames and short sequences.

## Project Structure

- `main.py` - Primary training entrypoint for CNN and RNN models.
- `models.py` - Defines `BallTrackingYOLO` and `RNNBallTracking` architectures.
- `data_utils.py` - Synthetic dataset generation and loading utilities.
- `constants.py` - Shared configuration constants for image size, sequence length, and dataset sizes.

## Overview

This project synthesizes training data by placing a ball image onto a video frame and creates target tensors representing ball position and confidence. It supports:

- Training a CNN model (`BallTrackingYOLO`) for single-frame ball localization.
- Training an RNN model (`RNNBallTracking`) on short video sequences for trajectory prediction.

## Requirements

The project depends on TensorFlow 1.x and a few Python libraries:

- `tensorflow==1.15.0`
- `scikit-video`
- `numpy`
- `matplotlib`
- `Pillow`

## Installation

1. Create a Python virtual environment.
2. Install dependencies:

```bash
pip install tensorflow==1.15.0 scikit-video numpy matplotlib pillow
```

> Note: The code uses `tensorflow.contrib` and eager APIs that are incompatible with TensorFlow 2.x.

## Data Preparation

Expected dataset layout:

- `1.mp4` — base video file.
- `ball_1.png` through `ball_7.png` — ball image assets.

Example:

```text
dataset/
  1.mp4
  ball_1.png
  ball_2.png
  ...
  ball_7.png
```

## Usage

Run training from the `ball_tracking` folder:

```bash
python main.py --dir /path/to/dataset --checkpoint_dir /path/to/checkpoints
```

### Train the CNN model only

```bash
python main.py --dir /path/to/dataset --checkpoint_dir /path/to/checkpoints --pretrain-cnn
```

### Train the RNN model

```bash
python main.py --dir /path/to/dataset --checkpoint_dir /path/to/checkpoints
```

## Command-Line Arguments

- `--dir` - Dataset/log directory. Default: `/Users/rambler/ball_tracking/dataset/`
- `--checkpoint_dir` - Checkpoint output directory. Default: `/Users/rambler/ball_tracking/checkpoints/`
- `--log_interval` - Log every N batches. Default: `10`
- `--num_epochs` - Number of epochs. Default: `1`
- `--batch_size` - Batch size. Default: `128`
- `--keep_probability` - Dropout keep probability. Default: `0.5`
- `--learning_rate` - Learning rate. Default: `0.01`
- `--no_gpu` - Disable GPU usage (note: GPU support is effectively hard-coded off in this version).
- `--pretrain-cnn` - Train the CNN model instead of the RNN.
- `--kernel-size` - Convolution kernel size. Default: `20`
- `--num-layer-1-filters` - Number of filters in first conv layer. Default: `8`
- `--num-layer-2-filters` - Number of filters in second conv layer. Default: `16`

## Notes

- Synthetic training data is generated from video frames plus randomly placed ball images.
- The output tensor is structured as a flattened grid for ball location and confidence values.
- The default code path uses CPU execution and may require modification for GPU training.

## License

No license is included with this repository. Add a license file if needed.
