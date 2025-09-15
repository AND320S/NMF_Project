# NMF with Hoyer Sparsity for Facial Feature Extraction

This project implements the Non-negative Matrix Factorization (NMF) algorithm, using an optimized Hoyer projection to enforce sparsity. It is applied to the ORL Face Dataset to extract sparse basis images that represent localized facial features.

## Project Structure

This project uses a simplified two-file structure:
- `main.py`: The main script to run experiments. It handles data loading, experiment configuration, and plotting.
- `algorithm.py`: Contains the core NMF logic and the optimized Hoyer projection algorithm.
- `images/`: A folder containing the output plots.
- `orl/`: Should contain the ORL face dataset (not included in this repo).

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/orl_nmf_project.git](https://github.com/your-username/orl_nmf_project.git)
    cd orl_nmf_project
    ```

2.  **Install Packages:** You will need `torch`, `numpy`, `matplotlib`, and `Pillow`. You can install them via pip:
    ```bash
    pip install torch numpy matplotlib Pillow
    ```
3.  **Download the Dataset:** Obtain the ORL Face Dataset and place the subject folders (e.g., `s1`, `s2`) inside a top-level `orl/` directory in the project folder.

## Usage

To run the experiments and generate the plots, execute the main script from the project's root directory:

```bash
python main.py
