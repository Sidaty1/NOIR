"""
Shenzhen Neural Operator Test Script (with Grid Sampling Support)
==================================================================

Test a trained Neural Operator on the test set with comprehensive evaluation.

For each test sample:
1. Optimize z_in from image using Input INR (on regular grid OR random points)
2. Optimize z_out from segmentation using Output INR (on regular grid OR random points)
3. Predict z_out_pred using Neural Operator from z_in
4. Compare predicted vs ground truth z_out
5. Reconstruct segmentations from both z_out and z_out_pred 
6. Compute metrics (Dice, IoU, Accuracy)
7. Generate visualizations

Output Structure:
    test_results/
    ├── visualizations/
    │   ├── 000_sample_vis.png
    │   └── ...
    ├── test_results.csv
    ├── test_summary.txt
    └── test_summary_plots.png

Usage:
    python test_no.py \
        --config config_file.yaml
    
"""

from pathlib import Path
import yaml
import argparse
import csv
import time

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch_geometric.data import Data


# Import NOIR components
from noir.inrs import ModulatedSiren
from noir.metalearning import graph_outer_step as outer_step
from noir.metalearning import graph_outer_step_direct
from noir.datasets import ShenzhenPairedDataset
from noir.datasets import ShenzhenSegmentationDataset
from noir.no import NeuralOperator, NeuralOperatorDeep
from noir.utils import *


# ---------------------------------------------------------------------------
# Main test function
# ---------------------------------------------------------------------------

def test_shenzhen_neural_operator(
    neural_operator_checkpoint,
    input_inr_checkpoint,
    output_inr_checkpoint,
    normalization_stats_file,
    data_root,
    save_dir='./test_results',
    inner_steps=10,
    visualize_all=True,
    device='cuda',
    image_size=(200, 200),
    original_size=(512, 512),
    num_points=None,
    use_regular_grid=False,
    regular_grid_resolution=None,
    num_classes=2,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=42,
    split_file=None,
    reconstruct_full_resolution=True,
    reconstruction_chunk_size=10000,
):
    """
    Test Shenzhen Neural Operator on test set.
    
    NEW: Supports regular grid sampling for optimization and full-resolution reconstruction.
    
    Args:
        use_regular_grid: If True, optimize latents on regular grid (faster)
        regular_grid_resolution: (H_grid, W_grid) or int for square grid
        reconstruct_full_resolution: If True, reconstruct at original image size
        reconstruction_chunk_size: Pixels per chunk for full-res reconstruction
    """
    
    # Setup
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    vis_dir = save_dir / 'visualizations'
    vis_dir.mkdir(exist_ok=True)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Parse regular_grid_resolution
    if use_regular_grid:
        if regular_grid_resolution is None:
            raise ValueError("regular_grid_resolution must be specified when use_regular_grid=True")
        if isinstance(regular_grid_resolution, int):
            regular_grid_resolution = (regular_grid_resolution, regular_grid_resolution)
    
    print(f"{'='*70}")
    print(f"Testing Shenzhen Neural Operator")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Results: {save_dir}")
    
    if use_regular_grid:
        H_grid, W_grid = regular_grid_resolution
        print(f"Optimization: Regular grid {H_grid}×{W_grid} = {H_grid * W_grid} points")
    elif num_points:
        print(f"Optimization: Random {num_points} points")
    else:
        print(f"Optimization: All pixels {image_size[0]}×{image_size[1]} = {image_size[0] * image_size[1]} points")
    
    if reconstruct_full_resolution:
        print(f"Reconstruction: Full resolution {image_size[0]}×{image_size[1]} (chunked with {reconstruction_chunk_size} points/chunk)")
    else:
        print(f"Reconstruction: Optimization resolution")
    
    # Load Neural Operator checkpoint
    print(f"\nLoading Neural Operator checkpoint...")
    no_checkpoint = torch.load(neural_operator_checkpoint, map_location=device)
    no_config = no_checkpoint['config']
    
    latent_dim_in = no_config['latent_dim_in']
    latent_dim_out = no_config['latent_dim_out']
    
    print(f"  Latent dim in: {latent_dim_in}")
    print(f"  Latent dim out: {latent_dim_out}")
    print(f"  Trained for {no_checkpoint['epoch']} epochs")
    print(f"  Best val loss: {no_checkpoint['val_loss']:.6f}")
    
    # Create Neural Operator
    if no_config.get('use_deep_network', False):
        neural_operator = NeuralOperatorDeep(
            latent_dim_in=latent_dim_in,
            latent_dim_out=latent_dim_out,
            hidden_dim=no_config['hidden_dims'][0] if no_config.get('hidden_dims') else 1024,
            num_blocks=len(no_config['hidden_dims']) if no_config.get('hidden_dims') else 3,
            activation='swish',
            dropout=0.0,
        ).to(device)
    else:
        neural_operator = NeuralOperator(
            latent_dim_in=latent_dim_in,
            latent_dim_out=latent_dim_out,
            hidden_dims=no_config.get('hidden_dims', [1024, 1024, 1024]),
            activation='relu',
            use_layer_norm=True,
            dropout=0.0,
        ).to(device)
    
    neural_operator.load_state_dict(no_checkpoint['neural_operator'])
    neural_operator.eval()
    
    print(f"✓ Neural Operator loaded")
    
    # Load normalization statistics
    print(f"\nLoading normalization statistics...")
    stats = torch.load(normalization_stats_file, map_location=device)
    
    z_in_mean = stats['z_in_mean'].to(device)
    z_in_std = stats['z_in_std'].to(device)
    z_out_mean = stats['z_out_mean'].to(device)
    z_out_std = stats['z_out_std'].to(device)
    
    print(f"✓ Normalization statistics loaded")
    
    # Load INRs
    print(f"\nLoading INRs...")
    
    input_checkpoint = torch.load(input_inr_checkpoint, map_location=device)
    input_config = input_checkpoint['config']
    
    input_inr = ModulatedSiren(
        dim_in=2,
        dim_hidden=input_config['hidden_dim'],
        dim_out=1,
        num_layers=input_config['num_layers'],
        w0=50.0,  # CRITICAL: Must match training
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
    
    print(f"✓ INRs loaded")
    
    # Load test dataset
    print(f"\nLoading test dataset...")
    
    testset = ShenzhenPairedDataset(
        path=data_root,
        split="test",
        latent_dim_in=latent_dim_in,
        latent_dim_out=latent_dim_out,
        image_size=image_size,
        original_size=original_size,
        num_points=num_points,
        use_regular_grid=use_regular_grid,
        regular_grid_resolution=regular_grid_resolution,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        n_classes=num_classes,
        split_file=split_file,
    )
    
    print(f"✓ Test dataset loaded: {len(testset)} samples")
    
    # Load full-resolution GT dataset if using sampling
    # (needed to get full GT labels when optimization uses sampled points)
    full_gt_dataset = None
    if use_regular_grid or num_points is not None:
        print(f"\nLoading full-resolution GT dataset for evaluation...")
        
        full_gt_dataset = ShenzhenSegmentationDataset(
            path=data_root,
            split="test",
            latent_dim=latent_dim_out,
            image_size=image_size,
            original_size=original_size,
            num_points=None,  # All pixels
            use_regular_grid=False,  # No sampling
            seed=seed,
            n_classes=num_classes,
            split_file=split_file,
        )
        print(f"✓ Full GT dataset loaded: {len(full_gt_dataset)} samples")
    
    # Determine optimization mode string for logging
    if use_regular_grid:
        H_grid, W_grid = regular_grid_resolution
        optimization_mode = f"Regular Grid {H_grid}×{W_grid}"
    elif num_points:
        optimization_mode = f"Random {num_points} points"
    else:
        optimization_mode = f"All pixels"
    
    # Test loop
    print(f"\n{'='*70}")
    print(f"Running Test on {len(testset)} samples")
    print(f"Optimization: {optimization_mode}")
    if reconstruct_full_resolution:
        print(f"Reconstruction: Full resolution {image_size[0]}×{image_size[1]}")
    print(f"{'='*70}")
    
    results = []

    # Timing accumulators
    times_inr_optim  = []   # Input INR optimization (z_in)
    times_neural_op  = []   # Neural Operator forward pass
    times_recon_pred = []   # Output INR reconstruction of z_out_pred
    
    for idx in tqdm(range(len(testset)), desc="Testing"):
        # Get sample
        input_graph, output_graph, key = testset[idx]
        
        input_graph = input_graph.to(device)
        output_graph = output_graph.to(device)
        
        # Get image info
        if hasattr(output_graph, 'image_shape'):
            if output_graph.image_shape.ndim > 1:
                H, W = output_graph.image_shape[0].tolist()
            else:
                H, W = output_graph.image_shape.tolist()
        else:
            H, W = image_size
        
        filename = output_graph.filename if hasattr(output_graph, 'filename') else f'sample_{idx}'
        
        # Optimize latents for this sample (on sampled points)
        num_points_in = input_graph.pos.shape[0]
        num_points_out = output_graph.pos.shape[0]
        
        input_graph.batch = torch.zeros(num_points_in, dtype=torch.long, device=device)
        output_graph.batch = torch.zeros(num_points_out, dtype=torch.long, device=device)
        
        input_graph.modulations = torch.zeros(1, latent_dim_in, device=device)
        output_graph.modulations = torch.zeros(1, latent_dim_out, device=device)
        
        # Optimize z_in — timed
        cuda_sync(device)
        t0 = time.perf_counter()
        input_outputs = outer_step(
            input_inr, input_graph, inner_steps, alpha_in,
            is_train=False, return_reconstructions=False,
            gradient_checkpointing=False, use_rel_loss=False, loss_type="mse",
        )
        cuda_sync(device)
        times_inr_optim.append(time.perf_counter() - t0)

        z_in = input_outputs['modulations']
        
        # Optimize z_out (GT fitting — not timed)
        output_outputs = outer_step(
            output_inr, output_graph, inner_steps, alpha_out,
            is_train=False, return_reconstructions=False,
            gradient_checkpointing=False, use_rel_loss=False, loss_type="mse",
        )
        z_out_gt = output_outputs['modulations']
        
        # Normalize
        z_in_norm = normalize_latent(z_in, z_in_mean, z_in_std)
        z_out_gt_norm = normalize_latent(z_out_gt, z_out_mean, z_out_std)
        
        # Predict z_out using Neural Operator — timed
        cuda_sync(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            z_out_pred_norm = neural_operator(z_in_norm)
        cuda_sync(device)
        times_neural_op.append(time.perf_counter() - t0)
        
        # Denormalize
        z_out_pred = denormalize_latent(z_out_pred_norm, z_out_mean, z_out_std)
        
        # Compute latent space metrics
        latent_mse = ((z_out_pred - z_out_gt) ** 2).mean().item()
        latent_mae = (z_out_pred - z_out_gt).abs().mean().item()
        
        # Get GT labels at FULL RESOLUTION
        # When using grid sampling, output_graph.labels only contains sampled points
        # We need the full-resolution GT for evaluation
        
        if full_gt_dataset is not None:
            # Using sampling: load full GT from pre-loaded dataset
            full_gt_graph, _ = full_gt_dataset.get(idx)
            gt_labels = full_gt_graph.labels  # (H*W,)
            gt_labels_img = gt_labels.cpu().numpy().reshape(H, W)
        else:
            # All pixels mode: GT labels are already full resolution
            gt_labels = output_graph.labels
            gt_labels_img = gt_labels.cpu().numpy().reshape(H, W)
        
        # Reconstruct segmentations at FULL RESOLUTION
        if reconstruct_full_resolution:
            # Reconstruct from z_out_gt at full resolution (not timed)
            seg_reconstruction_gt = reconstruct_full_resolution_no(
                output_inr, z_out_gt, (H, W), device, num_classes, alpha_out, 
                chunk_size=reconstruction_chunk_size, graph_out_step_direct_fn=graph_outer_step_direct
            )  # (H, W, num_classes)
            
            seg_probs_gt = seg_reconstruction_gt.reshape(-1, num_classes)  # (H*W, num_classes)
            seg_labels_gt = seg_probs_gt.argmax(dim=1).reshape(H, W).numpy()
            
            # Reconstruct from z_out_pred at full resolution — timed
            cuda_sync(device)
            t0 = time.perf_counter()
            seg_reconstruction_pred = reconstruct_full_resolution_no(
                output_inr, z_out_pred, (H, W), device, num_classes, alpha_out,
                chunk_size=reconstruction_chunk_size, graph_out_step_direct_fn=graph_outer_step_direct
            )  # (H, W, num_classes)
            cuda_sync(device)
            times_recon_pred.append(time.perf_counter() - t0)
            
            seg_probs_pred = seg_reconstruction_pred.reshape(-1, num_classes)  # (H*W, num_classes)
            seg_labels_pred = seg_probs_pred.argmax(dim=1).reshape(H, W).numpy()
            
        else:
            # Reconstruct at optimization resolution (using sampled points)
            coords = output_graph.pos
            
            # From z_out_gt (not timed)
            graph_gt = Data()
            graph_gt.pos = coords
            graph_gt.batch = torch.zeros(coords.shape[0], dtype=torch.long, device=device)
            graph_gt.images = torch.zeros(coords.shape[0], num_classes, device=device)
            graph_gt.modulations = z_out_gt
            
            with torch.no_grad():
                outputs_gt = graph_outer_step_direct(
                    output_inr, graph_gt, inner_steps=0, inner_lr=alpha_out,
                    is_train=False, return_reconstructions=True,
                    gradient_checkpointing=False, use_rel_loss=False, loss_type="mse",
                    use_provided_modulations=True,
                )
            
            seg_probs_gt = outputs_gt['reconstructions'].cpu()
            seg_labels_gt = seg_probs_gt.argmax(dim=1).reshape(H, W).numpy()
            
            # From z_out_pred — timed
            graph_pred = Data()
            graph_pred.pos = coords
            graph_pred.batch = torch.zeros(coords.shape[0], dtype=torch.long, device=device)
            graph_pred.images = torch.zeros(coords.shape[0], num_classes, device=device)
            graph_pred.modulations = z_out_pred
            
            cuda_sync(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                outputs_pred = graph_outer_step_direct(
                    output_inr, graph_pred, inner_steps=0, inner_lr=alpha_out,
                    is_train=False, return_reconstructions=True,
                    gradient_checkpointing=False, use_rel_loss=False, loss_type="mse",
                    use_provided_modulations=True,
                )
            cuda_sync(device)
            times_recon_pred.append(time.perf_counter() - t0)
            
            seg_probs_pred = outputs_pred['reconstructions'].cpu()
            seg_labels_pred = seg_probs_pred.argmax(dim=1).reshape(H, W).numpy()
        
        # Compute metrics (on full resolution GT)
        gt_labels_flat = torch.from_numpy(gt_labels_img).flatten()
        
        dice_per_class_gt, dice_gt = compute_dice_score_per_class(seg_probs_gt, gt_labels_flat, num_classes)
        dice_per_class_pred, dice_pred = compute_dice_score_per_class(seg_probs_pred, gt_labels_flat, num_classes)
        
        iou_per_class_gt, iou_gt = compute_iou_per_class(seg_probs_gt, gt_labels_flat, num_classes)
        iou_per_class_pred, iou_pred = compute_iou_per_class(seg_probs_pred, gt_labels_flat, num_classes)
        
        acc_gt = (seg_labels_gt == gt_labels_img).mean()
        acc_pred = (seg_labels_pred == gt_labels_img).mean()
        
        # Store metrics
        metrics = {
            'latent_mse': latent_mse,
            'latent_mae': latent_mae,
            'dice_gt': dice_gt,
            'dice_pred': dice_pred,
            'dice_per_class_gt': dice_per_class_gt,
            'dice_per_class_pred': dice_per_class_pred,
            'iou_gt': iou_gt,
            'iou_pred': iou_pred,
            'acc_gt': acc_gt,
            'acc_pred': acc_pred,
        }
        
        # Visualize
        if visualize_all:
            vis_path = vis_dir / f'{idx:03d}_{filename}_vis.png'
            visualize_sample_no(
                gt_labels_img, seg_labels_gt, seg_labels_pred,
                idx, filename, vis_path, metrics, num_classes,
                optimization_mode=optimization_mode
            )
        
        # Store results
        result = {
            'sample_idx': idx,
            'filename': filename,
            'latent_mse': latent_mse,
            'latent_mae': latent_mae,
            'dice_gt': dice_gt,
            'dice_pred': dice_pred,
            'iou_gt': iou_gt,
            'iou_pred': iou_pred,
            'acc_gt': acc_gt,
            'acc_pred': acc_pred,
            'dice_degradation': dice_pred - dice_gt,
            'iou_degradation': iou_pred - iou_gt,
            'time_input_inr_optim_s':       times_inr_optim[-1],
            'time_neural_operator_s':        times_neural_op[-1],
            'time_output_inr_recon_pred_s':  times_recon_pred[-1],
        }
        results.append(result)
    
    # Compute summary statistics
    print(f"\n{'='*70}")
    print(f"Computing Summary Statistics")
    print(f"{'='*70}")
    
    metrics_to_summarize = [
        'latent_mse', 'latent_mae',
        'dice_gt', 'dice_pred', 'dice_degradation',
        'iou_gt', 'iou_pred', 'iou_degradation',
        'acc_gt', 'acc_pred'
    ]
    
    summary_stats = {}
    for metric in metrics_to_summarize:
        values = [r[metric] for r in results if not np.isnan(r[metric])]
        if len(values) > 0:
            summary_stats[metric] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'median': np.median(values),
            }
    
    # Print summary
    print(f"\nTest Results Summary ({len(results)} samples):\n")
    
    print(f"OPTIMIZATION MODE: {optimization_mode}")
    if reconstruct_full_resolution:
        print(f"RECONSTRUCTION: Full resolution {H}×{W}")
    else:
        print(f"RECONSTRUCTION: Optimization resolution")
    
    print(f"\nLATENT SPACE:")
    print(f"  MSE: {summary_stats['latent_mse']['mean']:.6f} ± {summary_stats['latent_mse']['std']:.6f}")
    print(f"  MAE: {summary_stats['latent_mae']['mean']:.6f} ± {summary_stats['latent_mae']['std']:.6f}")
    
    print(f"\nOPTIMIZED z_out (Upper Bound):")
    print(f"  Dice: {summary_stats['dice_gt']['mean']:.4f} ± {summary_stats['dice_gt']['std']:.4f}")
    print(f"  IoU:  {summary_stats['iou_gt']['mean']:.4f} ± {summary_stats['iou_gt']['std']:.4f}")
    print(f"  Acc:  {summary_stats['acc_gt']['mean']:.4f} ± {summary_stats['acc_gt']['std']:.4f}")
    
    print(f"\nPREDICTED z_out (Neural Operator):")
    print(f"  Dice: {summary_stats['dice_pred']['mean']:.4f} ± {summary_stats['dice_pred']['std']:.4f}")
    print(f"  IoU:  {summary_stats['iou_pred']['mean']:.4f} ± {summary_stats['iou_pred']['std']:.4f}")
    print(f"  Acc:  {summary_stats['acc_pred']['mean']:.4f} ± {summary_stats['acc_pred']['std']:.4f}")
    
    print(f"\nDEGRADATION:")
    print(f"  Δ Dice: {summary_stats['dice_degradation']['mean']:+.4f} ± {summary_stats['dice_degradation']['std']:.4f}")
    print(f"  Δ IoU:  {summary_stats['iou_degradation']['mean']:+.4f} ± {summary_stats['iou_degradation']['std']:.4f}")

    # ── Inference timing summary ──────────────────────────────────────────
    arr_inr   = np.array(times_inr_optim)
    arr_no    = np.array(times_neural_op)
    arr_recon = np.array(times_recon_pred)

    print(f"\nInference Time (seconds, mean ± std over {len(results)} samples):")
    print(f"  Input INR optimization (z_in):        {arr_inr.mean():.4f} ± {arr_inr.std():.4f} s")
    print(f"  Neural Operator forward pass:          {arr_no.mean():.6f} ± {arr_no.std():.6f} s")
    print(f"  Output INR recon from z_out_pred:      {arr_recon.mean():.4f} ± {arr_recon.std():.4f} s")
    print(f"  Total pipeline (sum of above means):   {arr_inr.mean() + arr_no.mean() + arr_recon.mean():.4f} s")
    
    # Save results to CSV
    csv_path = save_dir / 'test_results.csv'
    with open(csv_path, 'w', newline='') as f:
        if len(results) > 0:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
    
    print(f"\n✓ Detailed results saved to: {csv_path}")
    
    # Save summary report
    report_path = save_dir / 'test_summary.txt'
    with open(report_path, 'w') as f:
        f.write("Shenzhen Neural Operator Test Results\n")
        f.write("="*70 + "\n\n")
        f.write(f"Test samples: {len(results)}\n")
        f.write(f"Optimization mode: {optimization_mode}\n")
        if reconstruct_full_resolution:
            f.write(f"Reconstruction: Full resolution {H}×{W}\n")
        f.write(f"Image size: {H}×{W}\n")
        f.write(f"Num classes: {num_classes}\n\n")
        
        f.write("Summary Statistics:\n")
        f.write("-"*70 + "\n")
        for metric in metrics_to_summarize:
            if metric in summary_stats:
                stats = summary_stats[metric]
                f.write(f"\n{metric.upper()}:\n")
                f.write(f"  Mean:   {stats['mean']:.6f}\n")
                f.write(f"  Std:    {stats['std']:.6f}\n")
                f.write(f"  Min:    {stats['min']:.6f}\n")
                f.write(f"  Max:    {stats['max']:.6f}\n")
                f.write(f"  Median: {stats['median']:.6f}\n")

        f.write("\n" + "-"*70 + "\n")
        f.write("Inference Time (seconds, mean ± std):\n")
        f.write(f"  Input INR optimization (z_in):        {arr_inr.mean():.4f} ± {arr_inr.std():.4f} s\n")
        f.write(f"  Neural Operator forward pass:          {arr_no.mean():.6f} ± {arr_no.std():.6f} s\n")
        f.write(f"  Output INR recon from z_out_pred:      {arr_recon.mean():.4f} ± {arr_recon.std():.4f} s\n")
        f.write(f"  Total pipeline (sum of above means):   {arr_inr.mean() + arr_no.mean() + arr_recon.mean():.4f} s\n")
    
    print(f"✓ Summary report saved to: {report_path}")
    
    # Create summary plots
    # plot_summary_no(results, save_dir / 'test_summary_plots.png', num_classes)
    # print(f"✓ Summary plots saved to: {save_dir / 'test_summary_plots.png'}")
    
    print(f"\n{'='*70}")
    print(f"✓ Testing Complete!")
    print(f"{'='*70}")
    print(f"Results saved to: {save_dir}/")
    
    return results, summary_stats

def main():
    parser = argparse.ArgumentParser(description='Test Shenzhen Neural Operator (with Grid Sampling)')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    # Parse regular_grid_resolution
    regular_grid_resolution = cfg['sampling'].get('regular_grid_resolution', None)
    if isinstance(regular_grid_resolution, list):
        regular_grid_resolution = regular_grid_resolution[0] if len(regular_grid_resolution) == 1 else tuple(regular_grid_resolution)

    test_shenzhen_neural_operator(
        neural_operator_checkpoint=cfg['checkpoints']['neural_operator'],
        input_inr_checkpoint=cfg['checkpoints']['input_inr'],
        output_inr_checkpoint=cfg['checkpoints']['output_inr'],
        normalization_stats_file=cfg['checkpoints']['normalization_stats'],
        data_root=cfg['data']['root'],
        image_size=tuple(cfg['data']['image_size']),
        original_size=tuple(cfg['data']['original_size']),
        num_classes=cfg['data']['num_classes'],
        train_ratio=cfg['splits']['train_ratio'],
        val_ratio=cfg['splits']['val_ratio'],
        test_ratio=cfg['splits']['test_ratio'],
        seed=cfg['splits']['seed'],
        split_file=cfg['splits']['split_file'],
        num_points=cfg['sampling']['num_points'],
        use_regular_grid=cfg['sampling']['use_regular_grid'],
        regular_grid_resolution=regular_grid_resolution,
        inner_steps=cfg['inference']['inner_steps'],
        reconstruct_full_resolution=cfg['inference']['reconstruct_full_resolution'],
        reconstruction_chunk_size=cfg['inference']['reconstruction_chunk_size'],
        visualize_all=cfg['inference']['visualize_all'],
        device=cfg['output']['device'],
        save_dir=cfg['output']['save_dir'],
    )


if __name__ == '__main__':
    main()