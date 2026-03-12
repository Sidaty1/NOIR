import numpy as np
import torch 
import math
import matplotlib.pyplot as plt

from torch.utils.data import Dataset
from tqdm import tqdm

from torch_geometric.data import Data

def degrade_resolution(image_np, grid_size):
    """
    Degrade image resolution by sampling on a regular grid and interpolating.
    
    Args:
        image_np: (H, W) numpy array
        grid_size: int or tuple (grid_H, grid_W)
        
    Returns:
        degraded_image: (H, W) numpy array with degraded resolution
    """
    from scipy.interpolate import RegularGridInterpolator
    
    H, W = image_np.shape
    
    # Handle scalar or tuple grid_size
    if isinstance(grid_size, int):
        grid_H = grid_W = grid_size
    else:
        grid_H, grid_W = grid_size
    
    # Create regular grid samples
    row_samples = np.linspace(0, H - 1, grid_H)
    col_samples = np.linspace(0, W - 1, grid_W)
    
    # Get pixel indices
    row_idx = np.round(row_samples).astype(int).clip(0, H - 1)
    col_idx = np.round(col_samples).astype(int).clip(0, W - 1)
    
    # Sample values on grid
    sparse_values = image_np[np.ix_(row_idx, col_idx)]
    
    # Create interpolator
    interp = RegularGridInterpolator(
        (row_samples, col_samples), sparse_values,
        method="linear", bounds_error=False, fill_value=None,
    )
    
    # Query all pixels
    row_full = np.arange(H, dtype=np.float32)
    col_full = np.arange(W, dtype=np.float32)
    rr, cc = np.meshgrid(row_full, col_full, indexing="ij")
    query_pts = np.stack([rr.ravel(), cc.ravel()], axis=-1)
    
    # Interpolate and reshape
    degraded = interp(query_pts).reshape(H, W).astype(np.float32)
    
    return np.clip(degraded, 0.0, 1.0)


def _sample_regular_grid(H, W, H_grid, W_grid):
    """
    Sample points on a regular grid.
    
    Args:
        H, W: Full image dimensions
        H_grid, W_grid: Grid resolution
        
    Returns:
        indices: (H_grid * W_grid,) indices into flattened image
    """
    # Create regular grid in normalized coordinates [0, 1]
    y_grid = torch.linspace(0, 1, H_grid)
    x_grid = torch.linspace(0, 1, W_grid)
    grid_y, grid_x = torch.meshgrid(y_grid, x_grid, indexing='ij')
    
    # Convert to pixel indices
    y_indices = (grid_y * (H - 1)).round().long()
    x_indices = (grid_x * (W - 1)).round().long()
    
    # Convert to flattened indices
    flat_indices = y_indices * W + x_indices
    indices = flat_indices.flatten()
    
    return indices


def plot_losses(train_losses, val_losses, save_path):
    """Plot and save training/validation losses"""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-o', label='Train Loss', linewidth=2, markersize=4)
    plt.plot(epochs, val_losses, 'r-s', label='Val Loss', linewidth=2, markersize=4)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if len(train_losses) > 0:
        min_train_idx = np.argmin(train_losses)
        min_val_idx = np.argmin(val_losses)
        plt.axhline(y=train_losses[min_train_idx], color='b', linestyle='--', alpha=0.3)
        plt.axhline(y=val_losses[min_val_idx], color='r', linestyle='--', alpha=0.3)
        
        plt.text(0.02, 0.98, f'Best Train: {train_losses[min_train_idx]:.6f} (epoch {min_train_idx+1})',
                 transform=plt.gca().transAxes, verticalalignment='top', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='blue', alpha=0.1))
        plt.text(0.02, 0.88, f'Best Val: {val_losses[min_val_idx]:.6f} (epoch {min_val_idx+1})',
                 transform=plt.gca().transAxes, verticalalignment='top', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='red', alpha=0.1))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_losses_no(train_losses, val_losses, save_path, early_stop_epoch=None):
    """Plot and save training/validation losses"""
    plt.figure(figsize=(12, 6))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-o', label='Train Loss', linewidth=2, markersize=4)
    plt.plot(epochs, val_losses, 'r-s', label='Val Loss', linewidth=2, markersize=4)
    
    if early_stop_epoch is not None:
        plt.axvline(x=early_stop_epoch, color='green', linestyle='--', linewidth=2, 
                   alpha=0.7, label=f'Early Stop (epoch {early_stop_epoch})')
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE on Normalized Latents)', fontsize=12)
    plt.title('Neural Operator Training (Cached Latents)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if len(train_losses) > 0:
        min_train_idx = np.argmin(train_losses)
        min_val_idx = np.argmin(val_losses)
        plt.axhline(y=train_losses[min_train_idx], color='b', linestyle='--', alpha=0.3)
        plt.axhline(y=val_losses[min_val_idx], color='r', linestyle='--', alpha=0.3)
        
        plt.text(0.02, 0.98, f'Best Train: {train_losses[min_train_idx]:.6f} (epoch {min_train_idx+1})',
                 transform=plt.gca().transAxes, verticalalignment='top', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='blue', alpha=0.1))
        plt.text(0.02, 0.88, f'Best Val: {val_losses[min_val_idx]:.6f} (epoch {min_val_idx+1})',
                 transform=plt.gca().transAxes, verticalalignment='top', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='red', alpha=0.1))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_reconstruction(inr, alpha, graph, split_name, epoch, save_path, 
                            inner_steps=50, device='cuda', outer_step_fn=None):
    """Visualize reconstruction of a single image"""
    inr.eval()
    
    # Get sample
    graph = graph.to(device)
    n_samples = 1
    
    # Get number of points and image shape
    num_points = graph.pos.shape[0]
    H, W = graph.image_shape.tolist()
    
    # Create batch indices
    graph.batch = torch.zeros(num_points, dtype=torch.long, device=device)
    
    # Initialize modulations
    latent_dim = inr.modulation_net.latent_dim
    modulations = torch.zeros(n_samples, latent_dim, device=device, requires_grad=True)
    graph.modulations = modulations
    
    # Optimize z
    outputs = outer_step_fn(
        inr,
        graph,
        inner_steps,
        alpha,
        is_train=False,
        return_reconstructions=True,
        gradient_checkpointing=False,
        use_rel_loss=False,
        loss_type="mse",
    )
    
    # Get reconstructions
    recon = outputs['reconstructions'].detach().cpu().numpy()  # (num_points, 1)
    gt = graph.images.detach().cpu().numpy()  # (num_points, 1)
    loss = outputs['loss'].item()
    
    # Extract single channel
    I_gt = gt[:, 0]
    I_recon = recon[:, 0]
    
    # Reshape to image if we have full grid
    if num_points == H * W:
        I_gt = I_gt.reshape(H, W)
        I_recon = I_recon.reshape(H, W)
    else:
        # Interpolate to grid
        coords = graph.pos.cpu().numpy()
        x = coords[:, 1] * (W - 1)
        y = coords[:, 0] * (H - 1)
        
        from scipy.interpolate import griddata
        grid_y, grid_x = np.mgrid[0:H-1:complex(H), 0:W-1:complex(W)]
        
        I_gt = griddata((y, x), I_gt, (grid_y, grid_x), method='cubic', fill_value=0)
        I_recon = griddata((y, x), I_recon, (grid_y, grid_x), method='cubic', fill_value=0)
    
    # Compute metrics
    mse = np.mean((I_gt - I_recon) ** 2)
    psnr = -10 * np.log10(mse + 1e-10)
    
    # Create visualization
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Ground truth
    axes[0].imshow(I_gt, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Ground Truth', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Reconstruction
    axes[1].imshow(I_recon, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title(f'Reconstruction\nPSNR: {psnr:.1f} dB', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Difference
    diff = np.abs(I_gt - I_recon)
    im = axes[2].imshow(diff, cmap='hot', vmin=0, vmax=0.3)
    axes[2].set_title(f'Difference\nMSE: {mse:.6f}', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046)
    
    # Histogram
    axes[3].hist(I_gt.flatten(), bins=50, alpha=0.5, label='GT', density=True)
    axes[3].hist(I_recon.flatten(), bins=50, alpha=0.5, label='Recon', density=True)
    axes[3].set_title('Intensity Histogram', fontsize=12, fontweight='bold')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    
    plt.suptitle(f'{split_name.upper()} - Epoch {epoch} - Loss: {loss:.6f}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    
    return psnr


def compute_dice_score(pred_probs, gt_labels, n_classes=2):
    """
    Compute Dice score for segmentation.
    
    Args:
        pred_probs: (N, n_classes) - predicted probabilities
        gt_labels: (N,) - ground truth labels
        n_classes: number of classes
    
    Returns:
        dice_score: mean Dice score across all classes
    """
    pred_labels = torch.argmax(pred_probs, dim=-1)  # (N,)
    
    dice_scores = []
    for c in range(n_classes):
        pred_c = (pred_labels == c).float()
        gt_c = (gt_labels == c).float()
        
        intersection = (pred_c * gt_c).sum()
        union = pred_c.sum() + gt_c.sum()
        
        if union > 0:
            dice = (2.0 * intersection) / (union + 1e-8)
            dice_scores.append(dice.item())
    
    return np.mean(dice_scores) if dice_scores else 0.0



def compute_dice_score_per_class(pred_probs, gt_labels, num_classes):
    """Compute Dice score per class and mean Dice"""
    pred_labels = pred_probs.argmax(dim=1)
    
    dice_scores = []
    
    for c in range(num_classes):
        pred_c = (pred_labels == c).float()
        gt_c = (gt_labels == c).float()
        
        intersection = (pred_c * gt_c).sum()
        union = pred_c.sum() + gt_c.sum()
        
        if union > 0:
            dice = (2.0 * intersection) / (union + 1e-8)
        else:
            dice = 1.0
        
        dice_scores.append(dice.item())
    
    return np.array(dice_scores), np.mean(dice_scores)



def compute_iou_per_class(pred_probs, gt_labels, num_classes):
    """Compute IoU per class and mean IoU"""
    pred_labels = pred_probs.argmax(dim=1)
    
    iou_scores = []
    
    for c in range(num_classes):
        pred_c = (pred_labels == c).float()
        gt_c = (gt_labels == c).float()
        
        intersection = (pred_c * gt_c).sum()
        union = pred_c.sum() + gt_c.sum() - intersection
        
        if union > 0:
            iou = intersection / (union + 1e-8)
        else:
            iou = 1.0
        
        iou_scores.append(iou.item())
    
    return np.array(iou_scores), np.mean(iou_scores)


def visualize_segmentation(inr, alpha, graph, split_name, epoch, save_path, 
                           inner_steps=50, device='cuda', n_classes=2, outer_step_fn=None):
    """Visualize segmentation reconstruction"""
    inr.eval()
    
    # Get sample
    graph = graph.to(device)
    n_samples = 1
    
    # Get number of points and image shape
    num_points = graph.pos.shape[0]
    H, W = graph.image_shape.tolist()
    
    # Create batch indices
    graph.batch = torch.zeros(num_points, dtype=torch.long, device=device)
    
    # Initialize modulations
    latent_dim = inr.modulation_net.latent_dim
    modulations = torch.zeros(n_samples, latent_dim, device=device, requires_grad=True)
    graph.modulations = modulations
    
    # Optimize z
    outputs = outer_step_fn(
        inr,
        graph,
        inner_steps,
        alpha,
        is_train=False,
        return_reconstructions=True,
        gradient_checkpointing=False,
        use_rel_loss=False,
        loss_type="mse",
    )
    
    # Get reconstructions
    recon = outputs['reconstructions'].detach().cpu()  # (num_points, n_classes)
    gt = graph.images.detach().cpu()  # (num_points, n_classes)
    gt_labels = graph.labels.detach().cpu()  # (num_points,)
    loss = outputs['loss'].item()
    
    # Get predicted labels
    pred_labels = torch.argmax(recon, dim=-1)  # (num_points,)
    
    # Compute Dice score
    dice = compute_dice_score(recon, gt_labels, n_classes)
    
    # Reshape to image if we have full grid
    if num_points == H * W:
        gt_mask = gt_labels.reshape(H, W).numpy()
        pred_mask = pred_labels.reshape(H, W).numpy()
        
        # Get class probabilities for visualization
        if n_classes == 2:
            gt_prob = gt[:, 1].reshape(H, W).numpy()  # Foreground probability
            pred_prob = recon[:, 1].reshape(H, W).numpy()
        else:
            gt_prob = gt_labels.reshape(H, W).numpy()
            pred_prob = pred_labels.reshape(H, W).numpy()
    else:
        # Interpolate to grid
        coords = graph.pos.cpu().numpy()
        x = coords[:, 1] * (W - 1)
        y = coords[:, 0] * (H - 1)
        
        from scipy.interpolate import griddata
        grid_y, grid_x = np.mgrid[0:H-1:complex(H), 0:W-1:complex(W)]
        
        gt_mask = griddata((y, x), gt_labels.numpy(), (grid_y, grid_x), 
                          method='nearest', fill_value=0)
        pred_mask = griddata((y, x), pred_labels.numpy(), (grid_y, grid_x), 
                            method='nearest', fill_value=0)
        
        if n_classes == 2:
            gt_prob = griddata((y, x), gt[:, 1].numpy(), (grid_y, grid_x), 
                              method='cubic', fill_value=0)
            pred_prob = griddata((y, x), recon[:, 1].numpy(), (grid_y, grid_x), 
                                method='cubic', fill_value=0)
        else:
            gt_prob = gt_mask
            pred_prob = pred_mask
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Ground truth mask
    axes[0, 0].imshow(gt_mask, cmap='tab20', vmin=0, vmax=n_classes-1)
    axes[0, 0].set_title('GT Segmentation', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Predicted mask
    axes[0, 1].imshow(pred_mask, cmap='tab20', vmin=0, vmax=n_classes-1)
    axes[0, 1].set_title(f'Predicted Segmentation\nDice: {dice:.4f}', 
                        fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Difference (errors)
    diff = (gt_mask != pred_mask).astype(float)
    im = axes[0, 2].imshow(diff, cmap='Reds', vmin=0, vmax=1)
    axes[0, 2].set_title('Prediction Errors', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(im, ax=axes[0, 2], fraction=0.046)
    
    # GT probabilities
    im1 = axes[1, 0].imshow(gt_prob, cmap='hot', vmin=0, vmax=1)
    axes[1, 0].set_title('GT Probabilities', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)
    
    # Predicted probabilities
    im2 = axes[1, 1].imshow(pred_prob, cmap='hot', vmin=0, vmax=1)
    axes[1, 1].set_title('Predicted Probabilities', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    plt.colorbar(im2, ax=axes[1, 1], fraction=0.046)
    
    # Probability difference
    prob_diff = np.abs(gt_prob - pred_prob)
    im3 = axes[1, 2].imshow(prob_diff, cmap='plasma', vmin=0, vmax=0.5)
    axes[1, 2].set_title('Probability Difference', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    plt.colorbar(im3, ax=axes[1, 2], fraction=0.046)
    
    plt.suptitle(f'{split_name.upper()} - Epoch {epoch} - Loss: {loss:.6f}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    
    return dice



class CachedLatentDataset(Dataset):
    """
    Dataset that returns pre-cached latent codes instead of raw images.
    
    This avoids expensive INR optimization every epoch.
    """
    
    def __init__(self, z_in_cached, z_out_cached, metadata=None):
        """
        Args:
            z_in_cached: (N, latent_dim_in) tensor of input latents
            z_out_cached: (N, latent_dim_out) tensor of output latents
            metadata: Optional list of metadata dicts
        """
        assert z_in_cached.shape[0] == z_out_cached.shape[0]
        
        self.z_in = z_in_cached
        self.z_out = z_out_cached
        self.metadata = metadata if metadata is not None else [{}] * len(z_in_cached)
        
    def __len__(self):
        return self.z_in.shape[0]
    
    def __getitem__(self, idx):
        return self.z_in[idx], self.z_out[idx], self.metadata[idx]


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve"""
    def __init__(self, patience=20, min_delta=1e-6, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, val_loss, epoch):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_epoch = epoch
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'  EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
        
        return self.early_stop


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, 
                                     num_cycles=0.5, last_epoch=-1):
    """Cosine learning rate schedule with warmup"""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)




def cache_latent_codes(input_inr, output_inr, dataset, alpha_in, alpha_out, 
                       inner_steps, device, split_name, outer_step_fn):
    """
    Optimize and cache all latent codes for a dataset.
    
    Args:
        input_inr: Trained input INR
        output_inr: Trained output INR
        dataset: ShenzhenPairedDataset
        alpha_in: Learning rate for input INR
        alpha_out: Learning rate for output INR
        inner_steps: Number of optimization steps
        device: Device
        split_name: 'train', 'val', or 'test'
        
    Returns:
        z_in_all: (N, latent_dim_in) cached input latents
        z_out_all: (N, latent_dim_out) cached output latents
        metadata_all: List of metadata dicts
    """
    print(f"\n{'='*70}")
    print(f"Caching Latent Codes for {split_name.upper()} Set")
    print(f"{'='*70}")
    
    input_inr.eval()
    output_inr.eval()
    
    latent_dim_in = input_inr.modulation_net.latent_dim
    latent_dim_out = output_inr.modulation_net.latent_dim
    
    z_in_list = []
    z_out_list = []
    metadata_list = []
    
    # Process each sample individually
    for idx in tqdm(range(len(dataset)), desc=f"Caching {split_name}"):
        # Get sample
        input_graph, output_graph, key = dataset[idx]
        
        input_graph = input_graph.to(device)
        output_graph = output_graph.to(device)
        
        # Add batch dimension
        if not hasattr(input_graph, 'batch') or input_graph.batch is None:
            num_points_in = input_graph.pos.shape[0]
            input_graph.batch = torch.zeros(num_points_in, dtype=torch.long, device=device)
        
        if not hasattr(output_graph, 'batch') or output_graph.batch is None:
            num_points_out = output_graph.pos.shape[0]
            output_graph.batch = torch.zeros(num_points_out, dtype=torch.long, device=device)
        
        # Initialize modulations
        input_graph.modulations = torch.zeros(1, latent_dim_in, device=device)
        output_graph.modulations = torch.zeros(1, latent_dim_out, device=device)
        
        # Optimize z_in
        #with torch.no_grad():
        input_outputs = outer_step_fn(
            input_inr,
            input_graph,
            inner_steps,
            alpha_in,
            is_train=False,
            return_reconstructions=False,
            gradient_checkpointing=False,
            use_rel_loss=False,
            loss_type="mse",
        )
        z_in = input_outputs['modulations'].detach().cpu()  # (1, latent_dim_in)
        
        # Optimize z_out
        #with torch.no_grad():
        output_outputs = outer_step_fn(
            output_inr,
            output_graph,
            inner_steps,
            alpha_out,
            is_train=False,
            return_reconstructions=False,
            gradient_checkpointing=False,
            use_rel_loss=False,
            loss_type="mse",
        )
        z_out = output_outputs['modulations'].detach().cpu()  # (1, latent_dim_out)
        
        z_in_list.append(z_in.squeeze(0))  # Remove batch dimension
        z_out_list.append(z_out.squeeze(0))
        
        # Store metadata
        metadata = {
            'filename': output_graph.filename if hasattr(output_graph, 'filename') else f'sample_{idx}',
            'input_loss': input_outputs['loss'].item(),
            'output_loss': output_outputs['loss'].item(),
        }
        metadata_list.append(metadata)
    
    # Stack into tensors
    z_in_all = torch.stack(z_in_list, dim=0)  # (N, latent_dim_in)
    z_out_all = torch.stack(z_out_list, dim=0)  # (N, latent_dim_out)
    
    print(f"\n✓ Cached {len(z_in_list)} latent code pairs")
    print(f"  z_in shape: {z_in_all.shape}")
    print(f"  z_out shape: {z_out_all.shape}")
    print(f"  Average input loss: {np.mean([m['input_loss'] for m in metadata_list]):.6f}")
    print(f"  Average output loss: {np.mean([m['output_loss'] for m in metadata_list]):.6f}")
    
    return z_in_all, z_out_all, metadata_list


def compute_normalization_stats(z_in_train, z_out_train):
    """
    Compute normalization statistics from training set latents.
    
    Args:
        z_in_train: (N, latent_dim_in) training input latents
        z_out_train: (N, latent_dim_out) training output latents
        
    Returns:
        stats: Dictionary containing mean and std
    """
    print(f"\n{'='*70}")
    print(f"Computing Normalization Statistics")
    print(f"{'='*70}")
    
    z_in_mean = z_in_train.mean(dim=0)  # (latent_dim_in,)
    z_in_std = z_in_train.std(dim=0)    # (latent_dim_in,)
    
    z_out_mean = z_out_train.mean(dim=0)  # (latent_dim_out,)
    z_out_std = z_out_train.std(dim=0)    # (latent_dim_out,)
    
    # Avoid division by zero
    z_in_std = torch.clamp(z_in_std, min=1e-6)
    z_out_std = torch.clamp(z_out_std, min=1e-6)
    
    stats = {
        'z_in_mean': z_in_mean,
        'z_in_std': z_in_std,
        'z_out_mean': z_out_mean,
        'z_out_std': z_out_std,
    }
    
    print(f"\nStatistics from {z_in_train.shape[0]} training samples:")
    print(f"\nz_in:")
    print(f"  Mean: {z_in_mean.mean().item():.6f} (range: [{z_in_mean.min().item():.6f}, {z_in_mean.max().item():.6f}])")
    print(f"  Std:  {z_in_std.mean().item():.6f} (range: [{z_in_std.min().item():.6f}, {z_in_std.max().item():.6f}])")
    
    print(f"\nz_out:")
    print(f"  Mean: {z_out_mean.mean().item():.6f} (range: [{z_out_mean.min().item():.6f}, {z_out_mean.max().item():.6f}])")
    print(f"  Std:  {z_out_std.mean().item():.6f} (range: [{z_out_std.min().item():.6f}, {z_out_std.max().item():.6f}])")
    
    return stats


def normalize_latent(z, mean, std):
    """Normalize latent code: z_norm = (z - mean) / std"""
    return (z - mean) / std


def denormalize_latent(z_norm, mean, std):
    """Denormalize latent code: z = z_norm * std + mean"""
    return z_norm * std + mean

def add_noise_to_latent(z, noise_std=0.01):
    """Add Gaussian noise to latent codes for augmentation"""
    if noise_std > 0:
        noise = torch.randn_like(z) * noise_std
        return z + noise
    return z



def reconstruct_full_resolution_no(inr, z, image_shape, device, num_classes, alpha, chunk_size=10000, graph_out_step_direct_fn=None):
    """
    Reconstruct at FULL RESOLUTION from latent code.
    
    Uses chunked inference to handle large images without OOM.
    
    Args:
        inr: Trained INR (input or output)
        z: Latent code (1, latent_dim) or (latent_dim,)
        image_shape: (H, W) full resolution image dimensions
        device: Device
        num_classes: Number of output channels (1 for image, n for segmentation)
        alpha: Learning rate parameter
        chunk_size: Number of pixels to process at once
        
    Returns:
        reconstruction: (H, W, num_classes) reconstructed image/segmentation
    """
    
    inr.eval()
    
    # Ensure z has batch dimension
    if z.ndim == 1:
        z = z.unsqueeze(0)
    
    H, W = image_shape
    total_pixels = H * W
    
    # Create full-resolution coordinate grid
    y_coords = torch.linspace(0, 1, H, device=device)
    x_coords = torch.linspace(0, 1, W, device=device)
    grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
    coords_full = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=-1)  # (H*W, 2)
    
    # Reconstruct in chunks
    reconstructions = []
    
    num_chunks = (total_pixels + chunk_size - 1) // chunk_size
    
    with torch.no_grad():
        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, total_pixels)
            
            # Get chunk coordinates
            coords_chunk = coords_full[start_idx:end_idx]  # (chunk_size, 2)
            num_points_chunk = coords_chunk.shape[0]
            
            # Create graph for this chunk
            graph = Data()
            graph.pos = coords_chunk
            graph.batch = torch.zeros(num_points_chunk, dtype=torch.long, device=device)
            graph.images = torch.zeros(num_points_chunk, num_classes, device=device)
            graph.modulations = z.to(device)
            
            # Reconstruct chunk
            outputs = graph_out_step_direct_fn(
                inr,
                graph,
                inner_steps=0,
                inner_lr=alpha,
                is_train=False,
                return_reconstructions=True,
                gradient_checkpointing=False,
                use_rel_loss=False,
                loss_type="mse",
                use_provided_modulations=True,
            )
            
            reconstructions.append(outputs['reconstructions'].cpu())  # (chunk_size, num_classes)
    
    # Concatenate all chunks
    reconstruction_flat = torch.cat(reconstructions, dim=0)  # (H*W, num_classes)
    reconstruction = reconstruction_flat.reshape(H, W, num_classes)  # (H, W, num_classes)
    
    return reconstruction


def visualize_sample_no(
    gt_labels_img, seg_labels_gt, seg_labels_pred,
    sample_idx, filename, save_path, metrics, num_classes,
    optimization_mode=""
):
    """
    Create comprehensive visualization for a single test sample.
    
    Shows:
    - Row 1: GT, Reconstruction from z_out (GT), Reconstruction from z_out (NO), Error map
    - Row 2: Dice scores, Metrics panel
    """
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 4, hspace=0.3, wspace=0.3)
    
    cmap = plt.cm.get_cmap('tab10', num_classes)
    
    # Row 1: Segmentation images
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(gt_labels_img, cmap=cmap, vmin=0, vmax=num_classes-1)
    ax1.set_title('Ground Truth\nSegmentation', fontsize=13, fontweight='bold', color='green')
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046, ticks=range(num_classes))
    
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(seg_labels_gt, cmap=cmap, vmin=0, vmax=num_classes-1)
    ax2.set_title(f'From z_out (Optimized)\nDice: {metrics["dice_gt"]:.3f}', 
                  fontsize=13, fontweight='bold', color='green')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, ticks=range(num_classes))
    
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(seg_labels_pred, cmap=cmap, vmin=0, vmax=num_classes-1)
    title_color = 'green' if metrics['dice_pred'] > 0.8 else 'orange' if metrics['dice_pred'] > 0.6 else 'red'
    ax3.set_title(f'From z_out_pred (NO)\nDice: {metrics["dice_pred"]:.3f}', 
                  fontsize=13, fontweight='bold', color=title_color)
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, ticks=range(num_classes))
    
    # Error map
    ax4 = fig.add_subplot(gs[0, 3])
    error_map = (gt_labels_img != seg_labels_pred).astype(float)
    im4 = ax4.imshow(error_map, cmap='hot', vmin=0, vmax=1)
    ax4.set_title(f'Error Map\nAcc: {1 - error_map.mean():.3f}', 
                  fontsize=13, fontweight='bold')
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, fraction=0.046)
    
    # Row 2: Dice scores comparison
    ax5 = fig.add_subplot(gs[1, 0:2])
    x = np.arange(num_classes)
    width = 0.35
    
    ax5.bar(x - width/2, metrics['dice_per_class_gt'], width, 
            label='z_out (Optimized)', color='blue', alpha=0.7, edgecolor='black')
    ax5.bar(x + width/2, metrics['dice_per_class_pred'], width, 
            label='z_out_pred (NO)', color='red', alpha=0.7, edgecolor='black')
    
    ax5.set_xlabel('Class', fontsize=12)
    ax5.set_ylabel('Dice Score', fontsize=12)
    ax5.set_title('Per-Class Dice Score Comparison', fontsize=13, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_ylim([0, 1.05])
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Metrics panel
    ax6 = fig.add_subplot(gs[1, 2:])
    ax6.axis('off')
    
    metrics_text = f"""
    Sample {sample_idx}: {filename}
    {'='*45}
    
    OPTIMIZATION MODE: {optimization_mode}
    
    LATENT SPACE:
      MSE (z_out):     {metrics['latent_mse']:.6f}
      MAE (z_out):     {metrics['latent_mae']:.6f}
    
    OPTIMIZED z_out (Upper Bound):
      Dice:            {metrics['dice_gt']:.4f}
      IoU:             {metrics['iou_gt']:.4f}
      Accuracy:        {metrics['acc_gt']:.4f}
    
    PREDICTED z_out_pred (Neural Operator):
      Dice:            {metrics['dice_pred']:.4f}
      IoU:             {metrics['iou_pred']:.4f}
      Accuracy:        {metrics['acc_pred']:.4f}
    
    DEGRADATION:
      Δ Dice:          {metrics['dice_pred'] - metrics['dice_gt']:+.4f}
      Δ IoU:           {metrics['iou_pred'] - metrics['iou_gt']:+.4f}
      Δ Accuracy:      {metrics['acc_pred'] - metrics['acc_gt']:+.4f}
    """
    
    ax6.text(0.05, 0.95, metrics_text, transform=ax6.transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.suptitle(f'Shenzhen Neural Operator Test - Sample {sample_idx}: {filename}', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_summary_no(results, save_path, num_classes):
    """Create summary distribution plots"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    metrics_to_plot = [
        ('latent_mse', 'Latent MSE', ''),
        ('latent_mae', 'Latent MAE', ''),
        ('dice_gt', 'Dice (Optimized z_out)', ''),
        ('dice_pred', 'Dice (Predicted z_out)', ''),
        ('iou_gt', 'IoU (Optimized z_out)', ''),
        ('iou_pred', 'IoU (Predicted z_out)', ''),
        ('dice_degradation', 'Dice Degradation', ''),
        ('iou_degradation', 'IoU Degradation', ''),
    ]
    
    for idx, (metric, title, unit) in enumerate(metrics_to_plot):
        ax = axes[idx]
        values = [r[metric] for r in results if not np.isnan(r[metric])]
        
        if len(values) > 0:
            ax.hist(values, bins=20, alpha=0.7, edgecolor='black', color='steelblue')
            mean_val = np.mean(values)
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label='Mean')
            ax.set_xlabel(f'{title} {unit}', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.set_title(f'{title}\nMean: {mean_val:.4f}', fontsize=11, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    plt.suptitle('Shenzhen Neural Operator Test Results Distribution', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------

def cuda_sync(device):
    """Synchronize CUDA before reading wall-clock time, if applicable."""
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)

