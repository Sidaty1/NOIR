"""
Shenzhen Input INR Training - Single Image Learning
====================================================
Trains Input INR to learn single image representations on Shenzhen dataset.

Each image gets its own optimized latent code z.
Input: (x, y, z) → Output: I(x, y)

Uses:
    - noir.inrs.ModulatedSiren 
    - noir.metalearning.graph_outer_step 
    - noir.datasets.ShenzhenSingleImageDataset
    - noir.utils

Usage:
    python train_input_inr.py \
        --config config_file.yaml
"""

import yaml
from pathlib import Path
import argparse

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader
from tqdm import tqdm


from noir.inrs import ModulatedSiren
from noir.metalearning import graph_outer_step as outer_step
from noir.datasets import ShenzhenSingleImageDataset
from noir.utils import *



def train_shenzhen_inr(
    data_root="/path/to/shenzhen",
    latent_dim=128,
    hidden_dim=256,
    num_layers=4,
    batch_size=8,
    num_epochs=100,
    lr_inr=1e-4,
    lr_code=1e-3,
    meta_lr_code=1e-5,
    inner_steps=3,
    test_inner_steps=10,
    num_points=None,  # None = use all pixels
    image_size=(200, 200),
    original_size=(512, 512),
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    device='cuda',
    save_dir='./shenzhen_inr_results',
    vis_interval=5,
    seed=42,
    use_mask=False,
    split_file=None
):
    """
    Train Input INR on Shenzhen images.
    
    Args:
        data_root: Path to Shenzhen dataset (contains 'img' and 'mask' folders)
        latent_dim: Latent code dimension
        hidden_dim: Hidden layer dimension
        num_layers: Number of SIREN layers
        batch_size: Batch size
        num_epochs: Training epochs
        lr_inr: Learning rate for INR
        lr_code: Inner loop learning rate
        meta_lr_code: Meta learning rate for alpha
        inner_steps: Inner loop steps
        test_inner_steps: Test inner loop steps
        num_points: Points to sample per image (None = all pixels)
        image_size: (H, W) downsampled image size
        original_size: (H, W) original image size
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for testing
        device: 'cuda' or 'cpu'
        save_dir: Checkpoint directory
        vis_interval: Visualize every N epochs
        seed: Random seed
        use_mask: Whether to use segmentation masks for the point sampling
    """
    
    # Setup
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    print(f"Device: {device}")
    print(f"Results will be saved to: {save_dir}")
    
    # Load datasets
    print(f"\nLoading Shenzhen single-image dataset from {data_root}...")
    print(f"Original size: {original_size}, Downsampled to: {image_size}")
    print(f"Split ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    
    trainset = ShenzhenSingleImageDataset(
        path=data_root,
        split="train",
        latent_dim=latent_dim,
        image_size=image_size,
        original_size=original_size,
        num_points=num_points,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        use_mask=use_mask,
        split_file=split_file
    )
    
    valset = ShenzhenSingleImageDataset(
        path=data_root,
        split="val",
        latent_dim=latent_dim,
        image_size=image_size,
        original_size=original_size,
        num_points=num_points,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        use_mask=use_mask,
        split_file=split_file
    )
    
    testset = ShenzhenSingleImageDataset(
        path=data_root,
        split="test",
        latent_dim=latent_dim,
        image_size=image_size,
        original_size=original_size,
        num_points=num_points,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        use_mask=use_mask,
        split_file=split_file
    )
    
    print(f"\n✓ Dataset Summary:")
    print(f"  Train: {len(trainset)} images")
    print(f"  Val: {len(valset)} images")
    print(f"  Test: {len(testset)} images")
    print(f"  Total: {len(trainset) + len(valset) + len(testset)} images")
    
    # DataLoaders
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False)
    
    # Get fixed samples for visualization
    train_vis_sample, _ = trainset.get(0)
    val_vis_sample, _ = valset.get(0)
    
    # Create a ModulatedSiren
    print(f"\nCreating a ModulatedSiren for Single Image Learning...")
    print(f"  Architecture: {num_layers} layers, {hidden_dim} hidden dim")
    print(f"  Input: (x, y) + latent z [dim_in=2, latent_dim={latent_dim}]")
    print(f"  Output: I(x,y) [dim_out=1]")
    
    inr = ModulatedSiren(
        dim_in=2,                      # (x, y) coordinates
        dim_hidden=hidden_dim,
        dim_out=1,                     # Single image intensity
        num_layers=num_layers,
        w0=50.0,
        w0_initial=30.0,
        use_bias=True,
        modulate_scale=False,
        modulate_shift=True,
        use_latent=True,
        latent_dim=latent_dim,
        modulation_net_dim_hidden=hidden_dim,
        modulation_net_num_layers=1,
        last_activation=nn.Sigmoid(),  # Intensities [0, 1]
    ).to(device)
    
    num_params = sum(p.numel() for p in inr.parameters())
    print(f"  Total parameters: {num_params:,}")
    
    # Alpha parameter
    alpha = nn.Parameter(torch.tensor([lr_code]).to(device))
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        [
            {"params": inr.parameters()},
            {"params": alpha, "lr": meta_lr_code, "weight_decay": 0},
        ],
        lr=lr_inr,
        weight_decay=0,
    )
    
    print(f"\n✓ Setup complete!")
    print(f"  Optimizer: AdamW(lr_inr={lr_inr}, meta_lr_code={meta_lr_code})")
    print(f"  Inner loop: {inner_steps} steps with initial lr={lr_code}")
    print(f"  Visualization interval: every {vis_interval} epochs")
    
    # Training history
    train_losses = []
    val_losses = []
    alpha_history = []
    
    # Training loop
    print(f"\n{'='*70}")
    print(f"Starting Shenzhen Single Image Input INR Training")
    print(f"{'='*70}")
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        
        # ======================
        # VALIDATION
        # ======================
        inr.eval()
        val_loss = 0.0
        
        for graph, idx in val_loader:
            n_samples = len(graph)
            graph = graph.to(device)
            
            # Initialize modulations
            graph.modulations = torch.zeros(n_samples, latent_dim, device=device)
            
            # Outer step
            outputs = outer_step(
                inr,
                graph,
                inner_steps,
                alpha,
                is_train=False,
                return_reconstructions=False,
                gradient_checkpointing=False,
                use_rel_loss=False,
                loss_type="mse",
            )
            
            val_loss += outputs["loss"].item() * n_samples
        
        val_loss /= len(valset)
        val_losses.append(val_loss)
        alpha_history.append(alpha.item())
        
        # ======================
        # TRAINING
        # ======================
        inr.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        
        for graph, idx in pbar:
            n_samples = len(graph)
            graph = graph.to(device)
            
            # Initialize modulations to zero
            graph.modulations = torch.zeros(n_samples, latent_dim, device=device)
            
            # outer step
            outputs = outer_step(
                inr,
                graph,
                inner_steps,
                alpha,
                is_train=True,
                return_reconstructions=False,
                gradient_checkpointing=False,
                use_rel_loss=False,
                loss_type="mse",
            )
            
            # Backward pass
            optimizer.zero_grad()
            outputs["loss"].backward(create_graph=False)
            nn.utils.clip_grad_value_(inr.parameters(), clip_value=1.0)
            optimizer.step()
            
            # Track
            train_loss += outputs["loss"].item() * n_samples
            pbar.set_postfix({
                'loss': f"{outputs['loss'].item():.6f}",
                'alpha': f"{alpha.item():.6f}"
            })
        
        train_loss /= len(trainset)
        train_losses.append(train_loss)
        
        # ======================
        # LOGGING
        # ======================
        print(f"\nEpoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss:   {val_loss:.6f}")
        print(f"  Alpha:      {alpha.item():.6f}")
        
        # ======================
        # LIVE VISUALIZATION
        # ======================
        
        # Update loss plot
        plot_losses(train_losses, val_losses, save_dir / 'losses.png')
        
        # Update reconstructions
        if (epoch + 1) % vis_interval == 0 or epoch == 0 or epoch == num_epochs - 1:
            print(f"  Updating visualizations...")
            
            train_psnr = visualize_reconstruction(
                inr, alpha, train_vis_sample, 'train', epoch + 1,
                save_dir / 'train_reconstruction.png',
                inner_steps=50, device=device, outer_step_fn=outer_step
            )
            print(f"    Train PSNR: {train_psnr:.1f} dB")
            
            val_psnr = visualize_reconstruction(
                inr, alpha, val_vis_sample, 'val', epoch + 1,
                save_dir / 'val_reconstruction.png',
                inner_steps=50, device=device, outer_step_fn=outer_step
            )
            print(f"    Val PSNR: {val_psnr:.1f} dB")
        
        # ======================
        # SAVE CHECKPOINT
        # ======================
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            
            checkpoint_path = save_dir / 'shenzhen_inr_best.pt'
            torch.save({
                'epoch': epoch + 1,
                'inr': inr.state_dict(),
                'optimizer': optimizer.state_dict(),
                'alpha': alpha,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'alpha_history': alpha_history,
                'config': {
                    'latent_dim': latent_dim,
                    'hidden_dim': hidden_dim,
                    'num_layers': num_layers,
                    'image_size': image_size,
                    'original_size': original_size,
                }
            }, checkpoint_path)
            
            print(f"  ✓ Saved best checkpoint (val_loss: {val_loss:.6f})")
        
        # Save current checkpoint
        current_checkpoint_path = save_dir / 'current_checkpoint.pt'
        torch.save({
            'epoch': epoch + 1,
            'inr': inr.state_dict(),
            'optimizer': optimizer.state_dict(),
            'alpha': alpha,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'alpha_history': alpha_history,
            'config': {
                'latent_dim': latent_dim,
                'hidden_dim': hidden_dim,
                'num_layers': num_layers,
                'image_size': image_size,
                'original_size': original_size,
            }
        }, current_checkpoint_path)
    
    # ======================
    # FINAL TEST
    # ======================
    print(f"\n{'='*70}")
    print(f"Final Testing")
    print(f"{'='*70}")
    
    # Load best checkpoint
    checkpoint = torch.load(save_dir / 'shenzhen_inr_best.pt')
    inr.load_state_dict(checkpoint['inr'])
    
    inr.eval()
    test_loss = 0.0
    
    for graph, idx in tqdm(test_loader, desc="Testing"):
        n_samples = len(graph)
        graph = graph.to(device)
        
        # Initialize modulations
        graph.modulations = torch.zeros(n_samples, latent_dim, device=device)
        
        # Test with more inner steps
        outputs = outer_step(
            inr,
            graph,
            test_inner_steps,
            alpha,
            is_train=False,
            return_reconstructions=False,
            gradient_checkpointing=False,
            use_rel_loss=False,
            loss_type="mse",
        )
        
        test_loss += outputs["loss"].item() * n_samples
    
    test_loss /= len(testset)
    
    print(f"\nTest Loss: {test_loss:.6f}")
    
    # Save final summary
    summary_path = save_dir / 'training_summary.txt'
    with open(summary_path, 'w') as f:
        f.write("Shenzhen Single Image Input INR Training Summary\n")
        f.write("="*50 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Latent dim: {latent_dim}\n")
        f.write(f"  Hidden dim: {hidden_dim}\n")
        f.write(f"  Num layers: {num_layers}\n")
        f.write(f"  Batch size: {batch_size}\n")
        f.write(f"  Epochs: {num_epochs}\n")
        f.write(f"  lr_inr: {lr_inr}\n")
        f.write(f"  lr_code: {lr_code}\n")
        f.write(f"  meta_lr_code: {meta_lr_code}\n")
        f.write(f"  Inner steps: {inner_steps}\n")
        f.write(f"  Image size: {image_size}\n")
        f.write(f"  Original size: {original_size}\n\n")
        f.write(f"Dataset:\n")
        f.write(f"  Train images: {len(trainset)}\n")
        f.write(f"  Val images: {len(valset)}\n")
        f.write(f"  Test images: {len(testset)}\n\n")
        f.write(f"Results:\n")
        f.write(f"  Best Val Loss: {best_val_loss:.6f} (epoch {np.argmin(val_losses)+1})\n")
        f.write(f"  Final Train Loss: {train_losses[-1]:.6f}\n")
        f.write(f"  Final Val Loss: {val_losses[-1]:.6f}\n")
        f.write(f"  Test Loss: {test_loss:.6f}\n")
        f.write(f"  Final Alpha: {alpha_history[-1]:.6f}\n")
    
    print(f"\n{'='*70}")
    print(f"✓ Training Complete!")
    print(f"{'='*70}")
    print(f"Best Val Loss: {best_val_loss:.6f}")
    print(f"Test Loss: {test_loss:.6f}")
    print(f"Results saved to: {save_dir}/")
    
    return test_loss

def main():
    parser = argparse.ArgumentParser(description='Train Shenzhen Single Image Input INR')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    train_shenzhen_inr(
        data_root=cfg['data']['root'],
        num_points=cfg['data']['num_points'],
        image_size=tuple(cfg['data']['image_size']),
        original_size=tuple(cfg['data']['original_size']),
        use_mask=cfg['data']['use_mask'],
        train_ratio=cfg['splits']['train_ratio'],
        val_ratio=cfg['splits']['val_ratio'],
        test_ratio=cfg['splits']['test_ratio'],
        seed=cfg['splits']['seed'],
        split_file=cfg['splits']['split_file'],
        latent_dim=cfg['model']['latent_dim'],
        hidden_dim=cfg['model']['hidden_dim'],
        num_layers=cfg['model']['num_layers'],
        batch_size=cfg['training']['batch_size'],
        num_epochs=cfg['training']['num_epochs'],
        lr_inr=cfg['training']['lr_inr'],
        lr_code=cfg['training']['lr_code'],
        meta_lr_code=cfg['training']['meta_lr_code'],
        inner_steps=cfg['training']['inner_steps'],
        test_inner_steps=cfg['training']['test_inner_steps'],
        device=cfg['output']['device'],
        save_dir=cfg['output']['save_dir'],
        vis_interval=cfg['output']['vis_interval'],
    )


if __name__ == '__main__':
    main()