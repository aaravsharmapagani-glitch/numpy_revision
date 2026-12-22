# NumPy Practice and Revision

A hands-on Jupyter notebook repository for practicing, testing, and revising core **NumPy** concepts—from array creation and multidimensional indexing to vectorized arithmetic and linear algebra.

## Repository Contents

- [`numpy.ipynb`](./Untitled7.ipynb) — Interactive practice notebook covering NumPy fundamentals with executable code cells and saved outputs.
- [`README.md`](./README.md) — Overview, topic breakdown, execution instructions, and why NumPy matters in modern AI/ML.
- [`.gitignore`](./.gitignore) — Standard Python and Jupyter ignore rules (including `.ipynb_checkpoints/`).

---

## What Is Covered in `Untitled7.ipynb`

The notebook walks through core NumPy workflows step by step:

1. **Importing & Setup**
   - Standard convention (`import numpy as np`) along with installation reminders (`pip`, Linux `apt`, and Python `venv` environments).
2. **Array Creation & Multidimensional Slicing**
   - Building 1D, 2D, and 3D `ndarray` structures.
   - Indexing and replacing slices in a 3D array (e.g., `b[:, 1, :] = [[9, 9], [9, 9]]`).
3. **Initializing Different Types of Arrays**
   - Zero and constant arrays: `np.zeros`, `np.ones` (with explicit `dtype="int16"`), `np.full`, and `np.full_like`.
   - Random arrays: uniform floats via `np.random.rand` and random integers via `np.random.randint`.
   - Identity matrices of varying sizes via `np.identity`.
4. **Repeating Arrays**
   - Duplicating array elements along a specific axis using `np.repeat(..., axis=0)`.
5. **Copying Arrays Safely**
   - Using `.copy()` instead of direct variable assignment to avoid unintended side effects from shared memory references.
6. **Element-Wise Math & Trigonometry**
   - Vectorized scalar operations (`+`, `-`, `*`, `/`, `**`) and array-to-array addition.
   - Trigonometric universal functions (`np.sin`, `np.cos`).
7. **Linear Algebra & Array Quirks**
   - Matrix multiplication with `np.matmul`.
   - Computing determinants with `np.linalg.det` (demonstrating a singular matrix with determinant `0.0`).
   - Observing how `np.array({1, 2, 3, 4})` stores a Python `set` as an object scalar rather than a sequence.

---

## How to Run the Notebook

### Option 1: Run Locally (Jupyter / VS Code)

1. **Clone the repository** and enter the project directory:
   ```bash
   git clone https://github.com/<your-username>/numpy-practice-and-revision.git
   cd numpy-practice-and-revision
   ```
2. **Create and activate a virtual environment** (recommended):
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install numpy jupyter
   ```
4. **Launch the notebook**:
   ```bash
   jupyter notebook Untitled7.ipynb
   ```
   Alternatively, open the folder in **VS Code** or **JupyterLab** (`jupyter lab`) and select your `.venv` Python kernel.

### Option 2: Run in Google Colab (Zero Setup)

Google Colab comes with NumPy pre-installed in the cloud:

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **File → Open notebook → GitHub**, search for your `numpy-practice-and-revision` repository, and select `Untitled7.ipynb` (or upload `Untitled7.ipynb` directly via **File → Upload notebook**).
3. Run cells interactively with **Shift + Enter**.

---

## Why Practicing and Mastering NumPy Is Essential in the AI Era

Even as modern AI workflows revolve around high-level deep learning frameworks, foundation models, and GPU-accelerated pipelines, **NumPy remains the foundational mental model and numerical bedrock of artificial intelligence**:

- **The Blueprint for Tensors Everywhere**: PyTorch (`torch.Tensor`), TensorFlow (`tf.Tensor`), and JAX (`jax.numpy`) intentionally mirror NumPy's API, broadcasting rules, axis indexing, slicing semantics, and `dtype` system. Mastering 2D/3D array indexing, `.shape`, and `.copy()` in NumPy directly translates to manipulating batches, sequences, embeddings, and image tensors in neural networks without shape mismatches or silent memory bugs.
- **Vectorized Math Over Python Loops**: Standard Python loops are far too slow for numerical computing and AI workloads. NumPy executes vectorized operations in compiled C/SIMD routines over contiguous memory blocks. Learning to express computations without explicit loops builds the exact parallel-thinking mindset needed for fast CPU pipelines and GPU/TPU kernels.
- **Linear Algebra Drives Every Modern Model**: From basic linear regression to Transformer self-attention ($QK^T / \sqrt{d_k}$), cosine similarity in vector search/RAG, and low-rank adaptation (LoRA), machine learning runs on matrix multiplication (`np.matmul`), norms, and decompositions (`np.linalg`). Practicing these operations directly builds intuition for how models transform representations.
- **Data Engineering, Evaluation, and Prototyping**: Real-world ML workflows rely heavily on NumPy under the hood—for preprocessing tabular and image arrays, computing loss metrics and evaluation scores, managing numerical precision (`float32`, `float16`, `int16`), and prototyping custom algorithms before porting them to accelerators.

Mastering NumPy turns "magic tensor shapes" into clear, predictable math—making every AI library you use faster to learn and easier to debug.
And there are more things may be more things are not in this numpy.ipynb notebook but you can explore the numpy with the help of Ai 
and i will also try to add more things (may be in another repo)