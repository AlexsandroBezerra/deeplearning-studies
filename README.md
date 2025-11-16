# My Deep Learning (PyTorch Study)

This repository is a small study project exploring neural networks with PyTorch. The main learning artifact is the Jupyter notebook `sample.ipynb`, which walks through building and training simple models end‑to‑end, including plotting results.

The notebook covers:

- Device setup and CUDA availability
- A minimal linear model trained to learn a line `y = 2x + 1`
- A small dataset utility with `torch.utils.data.Dataset` and `DataLoader`
- Training and evaluation loops with Mean Squared Error (MSE) loss and SGD optimizer
- Plotting loss curves and model vs. ground‑truth comparisons with Matplotlib
- A deeper multilayer perceptron (MLP) approximating a nonlinear function `cos(x/2)`


## Project structure

```
.
├── README.md               # You are here
├── requirements.txt        # Minimal Python dependencies
└── sample.ipynb            # Main study notebook (PyTorch basics)
```


## Prerequisites

- Python 3.10+ (3.12 supported)
- pip (or uv/pipx/conda, as you prefer)
- (Optional) NVIDIA GPU with CUDA for acceleration. The notebook will automatically select `cuda` if available, else `cpu`.


## Setup

It is recommended to use a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you plan to run the notebook, also ensure Jupyter is available:

```bash
pip install jupyter
```

If you have a CUDA‑capable GPU and want GPU acceleration, install a PyTorch build matching your CUDA runtime. See the official selector: https://pytorch.org/get-started/locally/


## Running the notebook

From the project root:

```bash
jupyter notebook
```

Then open `sample.ipynb` and execute the cells sequentially.


## What the notebook does

High‑level outline of `sample.ipynb`:

1. Device selection
   - Chooses `device = "cuda" if torch.cuda.is_available() else "cpu"`.

2. Linear model (learn `y = 2x + 1`)
   - Defines `LinearNetwork` with a single `nn.Linear(1, 1)` layer.
   - Generates synthetic data uniformly from an interval (e.g., `(-10, 10)`).
   - Uses `Dataset`/`DataLoader` for batches.
   - Trains with MSE loss and SGD optimizer.
   - Plots training/test loss and compares model predictions to ground truth.

3. MLP for a nonlinear function (`cos(x/2)`)
   - Defines `MultiLayerNetwork` with several `Linear` + `ReLU` layers.
   - Reuses the same train/test loops and plotting utilities.
   - Trains for more epochs (e.g., 20,001) and periodically visualizes approximation quality.

4. Utilities
   - `plot_losses(losses)`: visualize loss curves across epochs.
   - `plot_comparison(f, model, interval, samples)`: plot true function vs. model predictions.

Notes:
- Parts of the notebook text are in Portuguese (e.g., section titles). The code is self‑explanatory and commented.


## Reproducibility tips

- For quick iterations, reduce epochs in the notebook (e.g., `epochs = 200` for the linear model and `mlp_epochs = 2000` for the MLP) and/or lower the number of samples.
- Fix random seeds if you want repeatability:

```python
import torch, numpy as np, random
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
```


## Saving models (optional)

If you’d like to persist trained weights, you can save them into the `models/` folder. For example:

```python
import torch
from torch import nn

# Minimal example context
device = "cuda" if torch.cuda.is_available() else "cpu"
model = nn.Linear(1, 1).to(device)

# Save
torch.save(model.state_dict(), 'models/linear_network.pt')

# Load later
model = nn.Linear(1, 1).to(device)
model.load_state_dict(torch.load('models/linear_network.pt', map_location=device))
model.eval()
```


## Extending the project

- Try other functions (polynomials, piecewise functions, noisy data) by modifying the dataset’s `func`.
- Swap optimizers (Adam, RMSprop) and compare convergence.
- Experiment with different activation functions and depths for the MLP.
- Add regularization (weight decay, dropout) and observe effects.
- Log metrics with TensorBoard or Weights & Biases.


## Troubleshooting

- Torch CUDA not found: ensure you installed a PyTorch build compatible with your CUDA toolkit/driver. Use the official install selector linked above.
- Matplotlib plots not showing: in Jupyter, enable inline plotting with `%matplotlib inline` or ensure cells that create figures end with `plt.show()` (already included in the notebook’s helpers).
- Import errors: verify your virtual environment is active and dependencies are installed from `requirements.txt`.

