# Deep Learning Inductive Biases & Robustness Benchmarking (CIFAR-10)

This repository contains a comprehensive, PyTorch-based empirical study comparing **Multi-Layer Perceptrons (MLPs)** and **Convolutional Neural Networks (CNNs)** on the CIFAR-10 image classification dataset. 

The project investigates representation capacity, generalization capabilities under spatial perturbations, translation robustness, and the role of pooling layers as architectural inductive biases.

---

## 🚀 Key Experiments

### 1. Representation & Capacity Sweeps (MLP)
We implement a multi-layer perceptron (flattened input) and sweep through various configurations of hidden layers and widths (e.g., `[256, 128]`, `[512, 256]`, and `[768, 384]`) to analyze model capacity vs. validation and test performance.

### 2. Spatial Inductive Bias via Pixel Shuffling
To prove that MLPs lack spatial inductive bias, we execute a **pixel-shuffle permutation experiment** where pixel coordinates are shuffled with a fixed random mapping before feeding them into the network. 

### 3. CNN Inductive Bias & Hierarchy
We construct a baseline CNN with 3 convolutional blocks, max-pooling, and dense classification layers. We visualize intermediate feature map activations across different convolution layers to observe how deep networks build hierarchical abstractions (from edge-detectors to complex patterns).

### 4. Translation Robustness Comparison
We benchmark both architectures against systematic vertical and horizontal image translations (shifts). This evaluates how well the models generalize under spatial transformations.

### 5. Pooling Ablation Study
We perform an ablation study on the CNN by removing max-pooling layers (replacing them with strided convolutions for downsampling) to isolate and measure the contribution of pooling to translation invariance and final test accuracy.

---

## 📊 Experimental Results

Under matched training profiles, the following test accuracies were achieved on the CIFAR-10 evaluation split:

| Model Configuration | Description | Test Accuracy |
| :--- | :--- | :---: |
| **CNN Baseline** | 3 convolutional blocks + Max Pooling (spatial prior) | **56.80%** |
| **CNN No Pooling** | Strided convolutions for downsampling, no Max Pooling | **50.23%** |
| **MLP Baseline** | 2-layer dense network `[768, 384]` on flattened pixels | **45.80%** |
| **MLP Shuffled Pixels** | Baseline MLP with pixel order randomly permuted | **44.60%** |

### Key Observations
* **The CNN Advantage:** The CNN outperformed the baseline MLP by **11.0%**, demonstrating that spatial inductive biases (local connectivity and shared weights) drastically improve generalization on image data.
* **The Inductive Bias Proof:** The MLP's performance dropped by only **1.2%** under the pixel-shuffling permutation. Since the MLP treats inputs as unstructured vectors, it is practically indifferent to spatial location, proving it lacks a spatial prior.
* **Pooling Contribution:** Removing max-pooling layers caused a **6.57% drop** in CNN performance, proving that pooling is crucial for building spatial abstraction and translation invariance.
* **Robustness under Shift:** The CNN maintained a significant advantage over the MLP under systematic image translations, with the performance gap widening to **13.5%** at larger shifts.

---

## 📂 Project Structure

```text
.
├── assignment_4_solution.ipynb  # Main Jupyter notebook containing training and evaluation code
├── .gitignore                   # Standard Python/Jupyter gitignore (ignores large datasets)
└── README.md                    # Project documentation
```

---

## 🛠️ How to Setup and Run

### 1. Clone this Repository
```bash
git clone <your-repo-url>
cd dl_robustness_benchmark
```

### 2. Set Up Virtual Environment & Dependencies
Ensure you have Python 3.10+ installed.
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies:
pip install torch torchvision numpy pandas matplotlib seaborn jupyter
```

### 3. Place the CIFAR-10 Dataset
Due to GitHub's file size limit (100MB), the raw dataset is ignored by Git. 
1. Download the **CIFAR-10 Python version** [from the official website](https://www.cs.toronto.edu/~kriz/cifar.html).
2. Extract the file and place the directory `cifar-10-batches-py` inside a `data/` folder in the root directory:
   ```text
   dl_robustness_benchmark/
   └── data/
       └── cifar-10-batches-py/
   ```

### 4. Run the Notebook
Launch Jupyter Notebook and open `assignment_4_solution.ipynb`:
```bash
jupyter notebook
```
Ensure `FAST_RUN` is set to `False` in the notebook's setup cell to train the models fully (requires ~15 minutes on a modern GPU).
