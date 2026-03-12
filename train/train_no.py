"""
Shenzhen Neural Operator Training Script (with Cached Latents)
===============================================================
Train an MLP to map from input INR latent codes (z_in) to output INR latent codes (z_out).

KEY IMPROVEMENT: Cache latent codes once at the beginning, then reuse for all epochs.
This dramatically speeds up training (10-50× faster).

Training procedure:
    1. Optimize and cache all z_in and z_out on train/val/test sets
    2. Compute normalization statistics from cached training latents
    3. Create dataloaders that return cached latents directly
    4. Train Neural Operator using cached latents (no INR optimization per epoch)

Usage:
    python train_shenzhen_neural_operator_cached.py \
        --input-inr-checkpoint /path/to/input_inr.pt \
        --output-inr-checkpoint /path/to/output_inr.pt \
        --data-root /path/to/shenzhen
"""

import yaml
from pathlib import Path
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


# NOIR imports
from noir.inrs import ModulatedSiren
from noir.datasets import ShenzhenPairedDataset
from noir.no import NeuralOperator, NeuralOperatorDeep
from noir.utils import *
from noir.metalearning import graph_outer_step as outer_step
from noir.metalearning import graph_outer_step_direct


def train_neural_operator_cached(
    input_inr_checkpoint,
    output_inr_checkpoint,
    data_root="/path/to/shenzhen",
    latent_dim_in=1024,
    latent_dim_out=1024,
    hidden_dims=[1024, 1024, 1024],
    num_classes=2,
    batch_size=32,
    num_epochs=500,
    lr=1e-3,
    weight_decay=1e-4,
    dropout=0.2,
    noise_std=0.01,
    inner_steps=10,
    num_points=None,
    image_size=(200, 200),
    original_size=(512, 512),
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    device='cuda',
    save_dir='./neural_operator_cached_results',
    vis_interval=20,
    seed=42,
    split_file=None,
    use_deep_network=True,
    early_stopping_patience=50,
    warmup_epochs=10,
    cache_dir=None,
):
    """
    Train Neural Operator using cached latent codes.
    
    This is much faster than optimizing latents every epoch.
    """
    
    # Setup
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    if cache_dir is None:
        cache_dir = save_dir / 'cached_latents'
    else:
        cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"{'='*70}")
    print(f"Training Neural Operator with Cached Latents")
    print(f"Dataset: Shenzhen")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Save dir: {save_dir}")
    print(f"Cache dir: {cache_dir}")
    
    # Load INRs
    print(f"\nLoading trained INRs...")
    
    input_checkpoint = torch.load(input_inr_checkpoint, map_location=device)
    input_config = input_checkpoint['config']
    
    input_inr = ModulatedSiren(
        dim_in=2,
        dim_hidden=input_config['hidden_dim'],
        dim_out=1,
        num_layers=input_config['num_layers'],
        w0=50.0,
        w0_initial=30.0,
        use_bias=True,
        modulate_scale=False,
        modulate_shift=True,
        use_latent=True,
        latent_dim=input_config['latent_dim'],
        modulation_net_dim_hidden=input_config['hidden_dim'],
        modulation_net_num_layers=1,
        last_activation=nn.Sigmoid(),
    ).to(device)
    input_inr.load_state_dict(input_checkpoint['inr'])
    input_inr.eval()
    alpha_in = input_checkpoint['alpha']
    
    print(f"✓ Input INR loaded (latent_dim={input_config['latent_dim']})")
    
    output_checkpoint = torch.load(output_inr_checkpoint, map_location=device)
    output_config = output_checkpoint['config']
    
    output_inr = ModulatedSiren(
        dim_in=2,
        dim_hidden=output_config['hidden_dim'],
        dim_out=output_config['n_classes'],
        num_layers=output_config['num_layers'],
        w0=50.0,
        w0_initial=30.0,
        use_bias=True,
        modulate_scale=False,
        modulate_shift=True,
        use_latent=True,
        latent_dim=output_config['latent_dim'],
        modulation_net_dim_hidden=output_config['hidden_dim'],
        modulation_net_num_layers=1,
        last_activation=nn.Softmax(dim=-1),
    ).to(device)
    output_inr.load_state_dict(output_checkpoint['inr'])
    output_inr.eval()
    alpha_out = output_checkpoint['alpha']
    
    print(f"✓ Output INR loaded (latent_dim={output_config['latent_dim']})")
    
    # Freeze INRs
    for param in input_inr.parameters():
        param.requires_grad = False
    for param in output_inr.parameters():
        param.requires_grad = False
    
    # Load base datasets (for getting data, not training)
    print(f"\nLoading Shenzhen paired datasets...")
    
    trainset_base = ShenzhenPairedDataset(
        path=data_root,
        split="train",
        latent_dim_in=latent_dim_in,
        latent_dim_out=latent_dim_out,
        image_size=image_size,
        original_size=original_size,
        num_points=num_points,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        n_classes=num_classes,
        split_file=split_file,
    )
    
    valset_base = ShenzhenPairedDataset(
        path=data_root,
        split="val",
        latent_dim_in=latent_dim_in,
        latent_dim_out=latent_dim_out,
        image_size=image_size,
        original_size=original_size,
        num_points=num_points,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        n_classes=num_classes,
        split_file=split_file,
    )
    
    testset_base = ShenzhenPairedDataset(
        path=data_root,
        split="test",
        latent_dim_in=latent_dim_in,
        latent_dim_out=latent_dim_out,
        image_size=image_size,
        original_size=original_size,
        num_points=num_points,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        n_classes=num_classes,
        split_file=split_file,
    )
    
    print(f"✓ Base datasets loaded: Train={len(trainset_base)}, Val={len(valset_base)}, Test={len(testset_base)}")
    
    # ==================
    # CACHE LATENT CODES
    # ==================
    
    # Check if cached latents already exist
    train_cache_path = cache_dir / 'train_latents.pt'
    val_cache_path = cache_dir / 'val_latents.pt'
    test_cache_path = cache_dir / 'test_latents.pt'
    
    if train_cache_path.exists() and val_cache_path.exists() and test_cache_path.exists():
        print(f"\n{'='*70}")
        print(f"Loading Cached Latent Codes")
        print(f"{'='*70}")
        
        train_cache = torch.load(train_cache_path)
        z_in_train = train_cache['z_in']
        z_out_train = train_cache['z_out']
        metadata_train = train_cache['metadata']
        print(f"✓ Loaded train latents: {z_in_train.shape}")
        
        val_cache = torch.load(val_cache_path)
        z_in_val = val_cache['z_in']
        z_out_val = val_cache['z_out']
        metadata_val = val_cache['metadata']
        print(f"✓ Loaded val latents: {z_in_val.shape}")
        
        test_cache = torch.load(test_cache_path)
        z_in_test = test_cache['z_in']
        z_out_test = test_cache['z_out']
        metadata_test = test_cache['metadata']
        print(f"✓ Loaded test latents: {z_in_test.shape}")
        
    else:
        print(f"\nCached latents not found. Computing and caching...")
        
        # Cache train latents
        z_in_train, z_out_train, metadata_train = cache_latent_codes(
            input_inr, output_inr, trainset_base,
            alpha_in, alpha_out, inner_steps, device, 'train', outer_step_fn=outer_step
        )
        torch.save({
            'z_in': z_in_train,
            'z_out': z_out_train,
            'metadata': metadata_train,
        }, train_cache_path)
        print(f"✓ Saved train latents to: {train_cache_path}")
        
        # Cache val latents
        z_in_val, z_out_val, metadata_val = cache_latent_codes(
            input_inr, output_inr, valset_base,
            alpha_in, alpha_out, inner_steps, device, 'val', outer_step_fn=outer_step
        )
        torch.save({
            'z_in': z_in_val,
            'z_out': z_out_val,
            'metadata': metadata_val,
        }, val_cache_path)
        print(f"✓ Saved val latents to: {val_cache_path}")
        
        # Cache test latents
        z_in_test, z_out_test, metadata_test = cache_latent_codes(
            input_inr, output_inr, testset_base,
            alpha_in, alpha_out, inner_steps, device, 'test', outer_step_fn=outer_step
        )
        torch.save({
            'z_in': z_in_test,
            'z_out': z_out_test,
            'metadata': metadata_test,
        }, test_cache_path)
        print(f"✓ Saved test latents to: {test_cache_path}")
    
    # ==================
    # COMPUTE NORMALIZATION STATISTICS
    # ==================
    
    stats = compute_normalization_stats(z_in_train, z_out_train)
    
    z_in_mean = stats['z_in_mean'].to(device)
    z_in_std = stats['z_in_std'].to(device)
    z_out_mean = stats['z_out_mean'].to(device)
    z_out_std = stats['z_out_std'].to(device)
    
    # Save statistics
    torch.save(stats, save_dir / 'normalization_stats.pt')
    print(f"\n✓ Normalization statistics saved to: {save_dir / 'normalization_stats.pt'}")
    
    # ==================
    # CREATE CACHED DATASETS
    # ==================
    
    print(f"\n{'='*70}")
    print(f"Creating Cached Latent Datasets")
    print(f"{'='*70}")
    
    trainset = CachedLatentDataset(z_in_train, z_out_train, metadata_train)
    valset = CachedLatentDataset(z_in_val, z_out_val, metadata_val)
    testset = CachedLatentDataset(z_in_test, z_out_test, metadata_test)
    
    print(f"✓ Cached datasets created:")
    print(f"  Train: {len(trainset)} samples")
    print(f"  Val: {len(valset)} samples")
    print(f"  Test: {len(testset)} samples")
    
    # Create dataloaders
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"  Batch size: {batch_size}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # ==================
    # CREATE NEURAL OPERATOR
    # ==================
    
    print(f"\n{'='*70}")
    print(f"Creating Neural Operator")
    print(f"{'='*70}")
    
    if use_deep_network:
        neural_operator = NeuralOperatorDeep(
            latent_dim_in=latent_dim_in,
            latent_dim_out=latent_dim_out,
            hidden_dim=hidden_dims[0] if hidden_dims else 1024,
            num_blocks=len(hidden_dims) if hidden_dims else 3,
            activation='swish',
            dropout=dropout,
        ).to(device)
        print(f"  Architecture: Deep Neural Operator")
    else:
        neural_operator = NeuralOperator(
            latent_dim_in=latent_dim_in,
            latent_dim_out=latent_dim_out,
            hidden_dims=hidden_dims,
            activation='relu',
            use_layer_norm=True,
            dropout=dropout,
        ).to(device)
        print(f"  Architecture: Standard MLP")
    
    num_params = sum(p.numel() for p in neural_operator.parameters())
    print(f"  Total parameters: {num_params:,}")
    print(f"  Dropout: {dropout}")
    
    # ==================
    # OPTIMIZER & SCHEDULER
    # ==================
    
    optimizer = torch.optim.AdamW(
        neural_operator.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
    )
    
    num_training_steps = len(train_loader) * num_epochs
    num_warmup_steps = len(train_loader) * warmup_epochs
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )
    
    early_stopping = EarlyStopping(patience=early_stopping_patience, verbose=True)
    
    criterion = nn.MSELoss()
    
    print(f"\n✓ Setup complete!")
    print(f"  Optimizer: AdamW(lr={lr}, wd={weight_decay})")
    print(f"  Scheduler: Cosine with {warmup_epochs} epoch warmup")
    print(f"  Early stopping patience: {early_stopping_patience}")
    print(f"  Loss: MSE on normalized latents")
    
    # ==================
    # TRAINING LOOP
    # ==================
    
    print(f"\n{'='*70}")
    print(f"Starting Training (Using Cached Latents)")
    print(f"{'='*70}")
    print(f"This will be MUCH faster than optimizing latents every epoch!")
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        
        # VALIDATION
        neural_operator.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for z_in, z_out, metadata in val_loader:
                z_in = z_in.to(device)
                z_out = z_out.to(device)
                
                # Normalize
                z_in_norm = normalize_latent(z_in, z_in_mean, z_in_std)
                z_out_norm = normalize_latent(z_out, z_out_mean, z_out_std)
                
                # Forward
                z_out_pred_norm = neural_operator(z_in_norm)
                
                # Loss
                loss = criterion(z_out_pred_norm, z_out_norm)
                val_loss += loss.item() * z_in.shape[0]
        
        val_loss /= len(valset)
        val_losses.append(val_loss)
        
        # TRAINING
        neural_operator.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for z_in, z_out, metadata in pbar:
            z_in = z_in.to(device)
            z_out = z_out.to(device)
            
            # Normalize
            z_in_norm = normalize_latent(z_in, z_in_mean, z_in_std)
            z_out_norm = normalize_latent(z_out, z_out_mean, z_out_std)
            
            # Add noise augmentation
            if noise_std > 0:
                z_in_norm = add_noise_to_latent(z_in_norm, noise_std)
            
            # Forward
            z_out_pred_norm = neural_operator(z_in_norm)
            
            # Loss
            loss = criterion(z_out_pred_norm, z_out_norm)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(neural_operator.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item() * z_in.shape[0]
            pbar.set_postfix({
                'loss': f"{loss.item():.6f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
            })
        
        train_loss /= len(trainset)
        train_losses.append(train_loss)
        
        # Logging
        print(f"\nEpoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss:   {val_loss:.6f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")
        print(f"  Gap: {abs(train_loss - val_loss):.6f}")
        
        # Plot losses
        plot_losses_no(train_losses, val_losses, save_dir / 'losses.png')
        
        # Save checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            
            torch.save({
                'epoch': epoch + 1,
                'neural_operator': neural_operator.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'config': {
                    'latent_dim_in': latent_dim_in,
                    'latent_dim_out': latent_dim_out,
                    'hidden_dims': hidden_dims,
                    'use_deep_network': use_deep_network,
                    'normalized': True,
                    'dropout': dropout,
                    'weight_decay': weight_decay,
                    'noise_std': noise_std,
                    'cached_latents': True,
                }
            }, save_dir / 'neural_operator_best.pt')
            
            print(f"  ✓ Saved best checkpoint (val_loss: {val_loss:.6f})")
        
        # Early stopping
        if early_stopping(val_loss, epoch + 1):
            print(f"\n{'='*70}")
            print(f"Early stopping at epoch {epoch+1}")
            print(f"Best val loss: {early_stopping.best_loss:.6f} at epoch {early_stopping.best_epoch}")
            print(f"{'='*70}")
            
            plot_losses_no(train_losses, val_losses, save_dir / 'losses.png',
                       early_stop_epoch=early_stopping.best_epoch)
            break
    
    # ==================
    # FINAL TEST
    # ==================
    
    print(f"\n{'='*70}")
    print(f"Final Testing")
    print(f"{'='*70}")
    
    checkpoint = torch.load(save_dir / 'neural_operator_best.pt')
    neural_operator.load_state_dict(checkpoint['neural_operator'])
    neural_operator.eval()
    
    test_loss = 0.0
    
    with torch.no_grad():
        for z_in, z_out, metadata in tqdm(test_loader, desc="Testing"):
            z_in = z_in.to(device)
            z_out = z_out.to(device)
            
            # Normalize
            z_in_norm = normalize_latent(z_in, z_in_mean, z_in_std)
            z_out_norm = normalize_latent(z_out, z_out_mean, z_out_std)
            
            # Forward
            z_out_pred_norm = neural_operator(z_in_norm)
            
            # Loss
            loss = criterion(z_out_pred_norm, z_out_norm)
            test_loss += loss.item() * z_in.shape[0]
    
    test_loss /= len(testset)
    
    print(f"\nTest Loss: {test_loss:.6f}")
    
    # Save summary
    with open(save_dir / 'training_summary.txt', 'w') as f:
        f.write("Shenzhen Neural Operator Training Summary (Cached Latents)\n")
        f.write("="*60 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Latent dim in: {latent_dim_in}\n")
        f.write(f"  Latent dim out: {latent_dim_out}\n")
        f.write(f"  Hidden dims: {hidden_dims}\n")
        f.write(f"  Dropout: {dropout}\n")
        f.write(f"  Weight decay: {weight_decay}\n")
        f.write(f"  Noise std: {noise_std}\n")
        f.write(f"  Cached latents: True\n\n")
        f.write(f"Results:\n")
        f.write(f"  Best Val Loss: {best_val_loss:.6f}\n")
        f.write(f"  Test Loss: {test_loss:.6f}\n")
        f.write(f"  Epochs trained: {len(train_losses)}\n")
    
    print(f"\n{'='*70}")
    print(f"✓ Training Complete!")
    print(f"{'='*70}")
    print(f"Best Val Loss: {best_val_loss:.6f}")
    print(f"Test Loss: {test_loss:.6f}")
    print(f"\nCached latents saved to: {cache_dir}/")
    print(f"Model saved to: {save_dir}/")
    
    return test_loss


def main():
    parser = argparse.ArgumentParser(description='Train Neural Operator on Shenzhen (Cached Latents)')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    train_neural_operator_cached(
        input_inr_checkpoint=cfg['checkpoints']['input_inr'],
        output_inr_checkpoint=cfg['checkpoints']['output_inr'],
        data_root=cfg['data']['root'],
        num_points=cfg['data']['num_points'],
        image_size=tuple(cfg['data']['image_size']),
        original_size=tuple(cfg['data']['original_size']),
        num_classes=cfg['data']['num_classes'],
        train_ratio=cfg['splits']['train_ratio'],
        val_ratio=cfg['splits']['val_ratio'],
        test_ratio=cfg['splits']['test_ratio'],
        seed=cfg['splits']['seed'],
        split_file=cfg['splits']['split_file'],
        latent_dim_in=cfg['model']['latent_dim_in'],
        latent_dim_out=cfg['model']['latent_dim_out'],
        hidden_dims=cfg['model']['hidden_dims'],
        use_deep_network=cfg['model']['use_deep_network'],
        batch_size=cfg['training']['batch_size'],
        num_epochs=cfg['training']['num_epochs'],
        lr=cfg['training']['lr'],
        weight_decay=cfg['training']['weight_decay'],
        dropout=cfg['training']['dropout'],
        noise_std=cfg['training']['noise_std'],
        early_stopping_patience=cfg['training']['early_stopping_patience'],
        warmup_epochs=cfg['training']['warmup_epochs'],
        inner_steps=cfg['training']['inner_steps'],
        device=cfg['output']['device'],
        save_dir=cfg['output']['save_dir'],
        cache_dir=cfg['output']['cache_dir'],
        vis_interval=cfg['output']['vis_interval'],
    )

if __name__ == '__main__':
    main()