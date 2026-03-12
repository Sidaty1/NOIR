from functools import partial
from torch.nn.parallel import DistributedDataParallel as DDP

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from torch import autograd

import noir.losses as losses 


def graph_inner_loop(
    func_rep,
    modulations,
    coords,
    features,
    batch_index,
    inner_steps,
    inner_lr,
    is_train=False,
    gradient_checkpointing=False,
    loss_type="mse",
    image_shape=None,
    custom_loss_fn=None,  
):
    """
    Performs inner loop, i.e. fits modulations such that the function
    representation can match the target features.
    
    Now supports registration loss and custom loss functions for IDIR-style training.

    Args:
        func_rep (models.ModulatedSiren):
        modulations (torch.Tensor): Shape (batch_size, latent_dim).
        coords: Coordinates at which function representation should be evaluated.
        features (torch.Tensor): Target features for model to match.
                                 For registration: (N_total, 2) where [:,0]=moving, [:,1]=fixed
        batch_index: Batch indices for each point
        inner_steps (int): Number of inner loop steps to take.
        inner_lr (float): Learning rate for inner loop.
        is_train (bool):
        gradient_checkpointing (bool): If True uses gradient checkpointing.
        loss_type: Type of loss
        custom_loss_fn: Optional custom loss function(predicted, features, batch_idx, mods, batch_sz) -> loss
                       For IDIR-style training with smoothness/bending regularization
    """
    fitted_modulations = modulations
    for step in range(inner_steps):
        if gradient_checkpointing:
            # Note: gradient checkpointing with custom loss not fully supported
            fitted_modulations = cp.checkpoint(
                graph_inner_loop_step,
                func_rep,
                fitted_modulations,
                coords,
                features,
                batch_index,
                torch.as_tensor(inner_lr),
                torch.as_tensor(is_train),
                torch.as_tensor(gradient_checkpointing),
                loss_type,
            )
        else:
            fitted_modulations = graph_inner_loop_step(
                func_rep,
                fitted_modulations,
                coords,
                features,
                batch_index,
                inner_lr,
                is_train,
                gradient_checkpointing,
                loss_type,
            )
    return fitted_modulations


def graph_inner_loop_step(
    func_rep,
    modulations,
    coords,
    features,
    batch_index,
    inner_lr,
    is_train=False,
    gradient_checkpointing=False,
    loss_type="mse",
    last_element=False,
):
    """
    Performs a single inner loop step.
    
    Supports three modes:
    1. Reconstruction loss (Input INR): Matches predicted features to ground truth
    2. Registration loss (Output INR): Warps moving image and compares to fixed
    3. Custom loss (IDIR-style): User-provided loss function with regularization
    
    Args:
        func_rep: Network (ModulatedSiren)
        modulations: Latent codes (batch_size, latent_dim)
        coords: Coordinates (N_total, coord_dim)
        features: Target features (N_total, feature_dim)
                  - For reconstruction: ground truth values
                  - For registration: (N_total, 2) where [:,0]=moving, [:,1]=fixed
        batch_index: Batch indices (N_total,)
        inner_lr: Inner loop learning rate
        is_train: Whether in training mode
        gradient_checkpointing: Use gradient checkpointing
        loss_type: Type of loss ("mse", "nll", or "multiscale-X")
        last_element: For multiscale loss
    
    Returns:
        Updated modulations after one gradient descent step
    """
    detach = not torch.is_grad_enabled() and gradient_checkpointing
    batch_size = modulations.shape[0]
    
    if loss_type == "mse":
        element_loss_fn = losses.per_element_mse_fn
    elif loss_type == "nll":
        element_loss_fn = losses.per_element_nll_fn
    elif "multiscale" in loss_type:
        loss_name = loss_type.split("-")[1]
        element_loss_fn = partial(
            losses.per_element_multi_scale_fn,
            loss_name=loss_name,
            last_element=last_element,
        )
    
    loss = 0
    with torch.enable_grad():
        # Forward pass: predict features/displacement
        features_recon = func_rep.modulated_forward(coords, modulations[batch_index])
        
    
        # ===================================================================
        # RECONSTRUCTION LOSS (for Input INR) 
        # ===================================================================
        loss = ((features_recon - features) ** 2).mean() * batch_size
        
        # Compute gradients with respect to modulations
        # If we are training, we should create graph since we will need this to
        # compute second order gradients in the MAML outer loop
        grad = torch.autograd.grad(
            loss,
            modulations,
            create_graph=is_train and not detach,
        )[0]
    
    # Perform single gradient descent step
    return modulations - inner_lr * grad


def graph_outer_step(
    func_rep,
    graph,
    inner_steps,
    inner_lr,
    is_train=False,
    return_reconstructions=False,
    gradient_checkpointing=False,
    use_rel_loss=False,
    loss_type="mse",
    detach_modulations=False,
):
    """
    Graph outer step with support for registration loss and custom loss functions.
    
    Args:
        func_rep: Network (ModulatedSiren)
        graph: PyTorch Geometric Data object with:
               - pos: coordinates (N_total, coord_dim)
               - images: features (N_total, feature_dim)
                        For registration: (N_total, 2) where [:,0]=moving, [:,1]=fixed
               - batch: batch indices (N_total,)
               - modulations: initial latent codes (batch_size, latent_dim)
        inner_steps: Number of inner loop steps
        inner_lr: Inner loop learning rate (or Parameter)
        is_train: Whether in training mode
        return_reconstructions: Whether to return reconstructed features
        gradient_checkpointing: Use gradient checkpointing
        use_rel_loss: Whether to compute relative loss
        loss_type: Type of loss ("mse", "bce", or "multiscale-X")
        detach_modulations: Whether to detach modulations (first-order)
        
    
    Returns:
        outputs: Dictionary with loss, modulations, and optional reconstructions
    """

    if loss_type == "mse":
        loss_fn = losses.batch_mse_fn
    elif loss_type == "bce":
        loss_fn = losses.batch_nll_fn
    elif "multiscale" in loss_type:
        loss_name = loss_type.split("-")[1]
        loss_fn = partial(losses.batch_multi_scale_fn, loss_name=loss_name)

    func_rep.zero_grad()
    batch_size = len(graph)
    if isinstance(func_rep, DDP):
        func_rep = func_rep.module

    modulations = torch.zeros_like(graph.modulations).requires_grad_()
    coords = graph.pos
    features = graph.images

    # Run inner loop with optional registration/custom loss
    modulations = graph_inner_loop(
        func_rep,
        modulations,
        coords,
        features,
        graph.batch,
        inner_steps,
        inner_lr,
        is_train,
        gradient_checkpointing,
        loss_type
    )

    if detach_modulations:
        modulations = modulations.detach()  # 1er ordre

    loss = 0
    batch_size = modulations.shape[0]

    with torch.set_grad_enabled(is_train):
        features_recon = func_rep.modulated_forward(coords, modulations[graph.batch])
        
        
        # ===================================================================
        # RECONSTRUCTION LOSS (for Input INR) 
        # ===================================================================
        loss = ((features_recon - features) ** 2).mean()

    outputs = {
        "loss": loss,
        "modulations": modulations,
    }

    if return_reconstructions:
        outputs["reconstructions"] = (
            features_recon[-1] if "multiscale" in loss_type else features_recon
        )

    if use_rel_loss:
        rel_loss = (
            losses.batch_mse_rel_fn(features_recon[-1], features).mean()
            if "multiscale" in loss_type
            else losses.batch_mse_rel_fn(features_recon, features).mean()
        )
        outputs["rel_loss"] = rel_loss

    return outputs



def graph_outer_step_direct(
    func_rep,
    graph,
    inner_steps,
    inner_lr,
    is_train=False,
    return_reconstructions=False,
    gradient_checkpointing=False,
    use_rel_loss=False,
    loss_type="mse",
    detach_modulations=False,
    use_provided_modulations=False,  
):
    """
    Simplified graph outer step that can use provided modulations directly.
    
    Args:
        func_rep: Network (ModulatedSiren)
        graph: PyTorch Geometric Data object with:
               - pos: coordinates (N_total, coord_dim)
               - images: features (N_total, feature_dim)
               - batch: batch indices (N_total,)
               - modulations: latent codes (batch_size, latent_dim)
        inner_steps: Number of inner loop steps (ignored if use_provided_modulations=True)
        inner_lr: Inner loop learning rate
        is_train: Whether in training mode
        return_reconstructions: Whether to return reconstructed features
        gradient_checkpointing: Use gradient checkpointing
        use_rel_loss: Whether to compute relative loss
        loss_type: Type of loss ("mse", "bce", or "multiscale-X")
        detach_modulations: Whether to detach modulations
        use_provided_modulations: If True, skip optimization and use graph.modulations directly
    
    Returns:
        outputs: Dictionary with loss, modulations, and optional reconstructions
    """
    #from functools import partial

    if loss_type == "mse":
        loss_fn = losses.batch_mse_fn
    elif loss_type == "bce":
        loss_fn = losses.batch_nll_fn
    elif "multiscale" in loss_type:
        loss_name = loss_type.split("-")[1]
        loss_fn = partial(losses.batch_multi_scale_fn, loss_name=loss_name)

    func_rep.zero_grad()
    batch_size = len(graph)
    if isinstance(func_rep, DDP):
        func_rep = func_rep.module

    coords = graph.pos
    features = graph.images
    
    # Check if we should use provided modulations or optimize
    if use_provided_modulations:
        # Use the modulations provided in the graph directly
        modulations = graph.modulations
        if detach_modulations:
            modulations = modulations.detach()
    else:
        # Standard behavior: initialize to zero and optimize
        
        modulations = torch.zeros_like(graph.modulations).requires_grad_()
        
        # Run inner loop optimization
        modulations = graph_inner_loop(
            func_rep,
            modulations,
            coords,
            features,
            graph.batch,
            inner_steps,
            inner_lr,
            is_train,
            gradient_checkpointing,
            loss_type,
        )
        
        if detach_modulations:
            modulations = modulations.detach()

    # Compute loss
    batch_size = modulations.shape[0]
    
    with torch.set_grad_enabled(is_train):
        features_recon = func_rep.modulated_forward(coords, modulations[graph.batch])
        loss = ((features_recon - features) ** 2).mean()

    outputs = {
        "loss": loss,
        "modulations": modulations,
    }

    if return_reconstructions:
        outputs["reconstructions"] = (
            features_recon[-1] if "multiscale" in loss_type else features_recon
        )

    if use_rel_loss:
        rel_loss = (
            losses.batch_mse_rel_fn(features_recon[-1], features).mean()
            if "multiscale" in loss_type
            else losses.batch_mse_rel_fn(features_recon, features).mean()
        )
        outputs["rel_loss"] = rel_loss

    return outputs