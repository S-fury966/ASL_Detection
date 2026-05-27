# ASL Alphabet Detection

Real-time American Sign Language (ASL) **fingerspelling** recognition. A convolutional neural network classifies hand images into ASL letter signs (and a few control classes). The live demo uses your webcam, MediaPipe hand tracking, and a trained Keras model.

## How it works

1. **Training** (`notebooks/notebook_1.ipynb`): Images are loaded from folder-per-class datasets. A **MobileNetV2** backbone (ImageNet weights, fine-tuned) feeds dense layers with dropout. The model outputs 29 classes via softmax.
2. **Inference** (`backend/gesture.py`): MediaPipe detects one hand in the camera frame, crops the hand region (with padding), resizes to **224×224**, normalizes pixel values to `[0, 1]`, and runs the saved model. Predictions above a confidence threshold are shown on screen.

```
Webcam → MediaPipe (hand landmarks) → crop & resize 224×224 → MobileNetV2 classifier → label + confidence
```

## Model labels (29 classes)

The model predicts one of the following. Folder names under `data/Train_Alphabet/` match these labels.

| Label | Meaning |
|-------|---------|
| **A** – **Z** | ASL fingerspelling letters (26 classes) |
| **Blank** | No sign / empty or neutral hand pose (background class) |
| **del** | Delete gesture (intended for backspace in a spelling UI) |
| **space** | Space gesture (intended for word separation in a spelling UI) |

Alphabetical order used in code (index order for `argmax`):

`A`, `B`, `Blank`, `C`, `D`, `E`, `F`, `G`, `H`, `I`, `J`, `K`, `L`, `M`, `N`, `O`, `P`, `Q`, `R`, `S`, `T`, `U`, `V`, `W`, `X`, `Y`, `Z`, `del`, `space`

Training set: **29,532** images across **29** classes (`data/Train_Alphabet`).  
Validation set: **2,700** images across **27** classes (`data/Test_Alphabet`; test folders omit `del` and `space` in the current layout).

## Project structure

```
ASL/
├── backend/
│   └── gesture.py          # Real-time webcam inference
├── data/
│   ├── Train_Alphabet/     # Training images (one subfolder per class)
│   └── Test_Alphabet/      # Validation/test images
├── models/
│   └── asl_detection.keras # Trained model (required for live demo)
├── notebooks/
│   └── notebook_1.ipynb    # Data loading, training, and evaluation
├── requirements.txt
└── README.md
```

## Requirements

- **Python 3.10** (matches the training notebook environment)
- **Webcam** for real-time detection
- **GPU** optional but recommended for training (CPU works for inference)
- Main libraries: TensorFlow 2.10, Keras, OpenCV, MediaPipe, NumPy (see `requirements.txt`)

## Setup

From the project root:

```bash
cd c:\projects\ASL

# Recommended: use a virtual environment
python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

Ensure the trained weights exist at `models/asl_detection.keras`. If you retrain in the notebook, save the model there:

```python
model.save(r"models/asl_detection.keras")
```

## Run real-time detection

1. Activate your environment and install dependencies (see above).
2. Confirm `models/asl_detection.keras` is present.
3. If your project is not at `C:\projects\ASL`, update `MODEL_PATH` in `backend/gesture.py` to point to your `.keras` file.
4. Start the app:

```bash
python backend/gesture.py
```

- A window shows the camera feed, hand landmarks, **prediction**, **confidence**, and **FPS**.
- Hold ASL letter signs in view of the camera; the model updates when confidence is at least **40%** (`PREDICTION_THRESHOLD` in `gesture.py`).
- Press **`q`** to quit.

## Train or evaluate the model

1. Place dataset folders as described above (or adjust paths in the notebook).
2. Open and run `notebooks/notebook_1.ipynb` (Jupyter or JupyterLab):

```bash
jupyter lab
# or
jupyter notebook
```

The notebook:

- Loads train/val data at 224×224 with augmentation on the training set
- Builds MobileNetV2 + GlobalAveragePooling2D + dense head (29-way softmax)
- Trains for up to 60 epochs with early stopping and learning-rate reduction
- Includes a sample single-image prediction

After training, save the model to `models/asl_detection.keras` for use with `gesture.py`.

## Configuration

| Setting | Location | Default |
|---------|----------|---------|
| Model file | `backend/gesture.py` → `MODEL_PATH` | `models/asl_detection.keras` |
| Input size | `gesture.py` / training | 224×224 |
| Min confidence to show label | `PREDICTION_THRESHOLD` | 40% |
| Hand crop padding | `PADDING` | 30 px |

## Notes

- This project targets **ASL alphabet fingerspelling**, not full ASL words or sentences.
- Live inference preprocesses crops with **simple `/255` normalization**; training uses the same scaling in the dataset pipeline. Keep preprocessing consistent if you change either path.
- Good lighting and a clear hand in frame improve accuracy.
- The `del` and `space` classes are trained for UI control; wire them in application logic if you build a text composer on top of letter predictions.

## License

Add your license here if you distribute this project.
