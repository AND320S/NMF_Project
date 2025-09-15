import os
import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Import the custom algorithm module
import algorithm

## --- Data Loading ---
def load_orl(root, max_images=None):
    """Loads the ORL face dataset from the specified root directory."""
    data = []
    count = 0
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    for subdir in sorted(os.listdir(root)):
        subpath = os.path.join(root, subdir)
        if os.path.isdir(subpath):
            for f in sorted(os.listdir(subpath)):
                if f.endswith(".pgm"):
                    img = np.array(Image.open(os.path.join(subpath, f)).convert("L"), dtype=np.float32)
                    data.append(img.flatten())
                    count += 1
                    if max_images and count >= max_images: break
        if max_images and count >= max_images: break
    if not data:
        raise ValueError(f"No '.pgm' images found in {root}")
    return np.array(data).T

## --- Plotting ---
def plot_sparsity_grid(nmf_results, sH_values, sW_values, rank, img_shape, title):
    """Plots the NMF basis images from pre-computed results in a grid."""
    n_rows, n_cols = len(sH_values), len(sW_values)
    fig = plt.figure(figsize=(20, 20))
    fig.suptitle(title, fontsize=24, y=0.98)
    outer_grid = gridspec.GridSpec(n_rows, n_cols, wspace=0.1, hspace=0.1)

    for i, sH_val in enumerate(sH_values):
        for j, sW_val in enumerate(sW_values):
            W = nmf_results[(sW_val, sH_val)]
            inner_grid = gridspec.GridSpecFromSubplotSpec(
                int(np.ceil(np.sqrt(rank))), int(np.ceil(np.sqrt(rank))),
                subplot_spec=outer_grid[i, j], wspace=0.0, hspace=0.0
            )
            ax = plt.Subplot(fig, outer_grid[i, j])
            if i == 0: ax.set_title(f'sW={sW_val:.2f}', fontsize=16, pad=20)
            if j == 0: ax.set_ylabel(f'sH={sH_val:.2f}', fontsize=16, labelpad=40)
            ax.set_xticks([]); ax.set_yticks([])
            fig.add_subplot(ax)
            for k in range(rank):
                ax_inner = plt.Subplot(fig, inner_grid[k])
                ax_inner.imshow(W[:, k].reshape(img_shape), cmap="gray_r")
                ax_inner.axis('off')
                fig.add_subplot(ax_inner)
    return fig

## --- Main Execution ---
def main():
    """Main function to configure and run all NMF experiments."""
    # 1. Configuration
    orl_path = "./orl"
    img_shape = (112, 92)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 2. Load and Prepare Data
    print("Loading ORL dataset...")
    try:
        V_orl = load_orl(orl_path, max_images=100)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}\nPlease ensure the 'orl' dataset folder exists.")
        return
    V = torch.tensor(V_orl, dtype=torch.float32)
    V_norm = V - V.min()
    V = V_norm / (V_norm.max() + 1e-9)

    # 3. Run Experiments and Store Results
    def run_and_store_experiments(sH_values, sW_values, rank):
        results = {}
        for sH in sH_values:
            for sW in sW_values:
                print(f"\n--- Running NMF for sW={sW:.2f}, sH={sH:.2f} ---")
                W, _ = algorithm.run_nmf_hoyer(
                    V=V, rank=rank, max_iter=200,
                    sparsity_W=sW, sparsity_H=sH,
                    loss="euclidean", device=device
                )
                results[(sW, sH)] = W
        return results

    # Create images directory if it doesn't exist
    if not os.path.exists('images'):
        os.makedirs('images')

    # Experiment 1: 3x3 Grid
    print("\n--- Starting Experiment 1: 3x3 Grid ---")
    sparsity_values = [0.25, 0.5, 0.75]
    results_3x3 = run_and_store_experiments(sparsity_values, sparsity_values, rank=49)
    fig1 = plot_sparsity_grid(results_3x3, sparsity_values, sparsity_values, 49, img_shape, 'NMF Basis Images for Varying Sparsity')
    fig1.savefig("images/nmf_3x3_sparsity_grid.png")
    print("Saved 3x3 grid plot to images/nmf_3x3_sparsity_grid.png")
    
    # Experiment 2: 5x5 Neighborhood Grid
    print("\n--- Starting Experiment 2: 5x5 Neighborhood Grid ---")
    sW_base, sH_base = 0.5, 0.25
    steps = np.linspace(-0.1, 0.1, 5)
    neighborhood_sW = np.clip(sW_base + steps, 0, 1)
    neighborhood_sH = np.clip(sH_base + steps, 0, 1)
    results_5x5 = run_and_store_experiments(neighborhood_sH, neighborhood_sW, rank=49)
    fig2 = plot_sparsity_grid(results_5x5, neighborhood_sH, neighborhood_sW, 49, img_shape, f'NMF Basis Images for Neighborhood (sW≈{sW_base}, sH≈{sH_base})')
    fig2.savefig("images/nmf_5x5_neighborhood_grid_49_bases.png")
    print("Saved 5x5 grid plot to images/nmf_5x5_neighborhood_grid_49_bases.png")

if __name__ == "__main__":
    main()
