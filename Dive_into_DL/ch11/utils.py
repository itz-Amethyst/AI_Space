import torch
import matplotlib.pyplot as plt


def show_heatmaps(matrices, xlabel, ylabel, titles=None, figsize=(5, 5), cmap='Reds'):
    """Improved heatmap visualization for attention weights."""
    num_rows, num_cols, _, _ = matrices.shape
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize, 
                             sharex=True, sharey=True, squeeze=False)
    
    pcm = None
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            pcm = ax.imshow(matrix.detach().cpu().numpy(), cmap=cmap)
            
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles and j < len(titles):
                ax.set_title(titles[j])
    
    # Fixed: Use the last pcm for colorbar
    if pcm is not None:
        fig.colorbar(pcm, ax=axes, shrink=0.6, pad=0.02)
    
    plt.tight_layout()
    plt.show()

attention_weights = torch.eye(10).reshape((1, 1, 10, 10))
show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries', titles=['Attention'])