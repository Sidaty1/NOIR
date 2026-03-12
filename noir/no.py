"""
Neural Operator Architecture
=============================
MLP that maps from input latent codes (z_in) to output latent codes (z_out).

Architecture: Simple feedforward network with skip connections.
"""

import torch
import torch.nn as nn


class NeuralOperator(nn.Module):
    """
    Neural Operator: Maps z_in → z_out
    
    Simple MLP with residual connections that learns the mapping
    from input INR latent space to output INR latent space.
    """
    
    def __init__(
        self,
        latent_dim_in=2048,
        latent_dim_out=2048,
        hidden_dims=[2048, 2048, 2048],
        activation='relu',
        use_layer_norm=True,
        dropout=0.1,
    ):
        """
        Args:
            latent_dim_in: Input latent dimension (from input INR)
            latent_dim_out: Output latent dimension (for output INR)
            hidden_dims: List of hidden layer dimensions
            activation: Activation function ('relu', 'gelu', 'elu')
            use_layer_norm: Whether to use layer normalization
            dropout: Dropout probability
        """
        super().__init__()
        
        self.latent_dim_in = latent_dim_in
        self.latent_dim_out = latent_dim_out
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build layers
        layers = []
        dims = [latent_dim_in] + hidden_dims
        
        for i in range(len(dims) - 1):
            # Linear layer
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            
            # Layer normalization
            if use_layer_norm:
                layers.append(nn.LayerNorm(dims[i + 1]))
            
            # Activation
            layers.append(self.activation)
            
            # Dropout
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        
        # Final layer to output dimension
        layers.append(nn.Linear(dims[-1], latent_dim_out))
        
        self.mlp = nn.Sequential(*layers)
        
        # Skip connection (if dimensions match)
        self.use_skip = (latent_dim_in == latent_dim_out)
        if not self.use_skip and latent_dim_in != latent_dim_out:
            # Projection for skip connection
            self.skip_projection = nn.Linear(latent_dim_in, latent_dim_out)
            self.use_skip = True
    
    def forward(self, z_in):
        """
        Forward pass: z_in → z_out
        
        Args:
            z_in: (batch_size, latent_dim_in) input latent codes
            
        Returns:
            z_out: (batch_size, latent_dim_out) predicted output latent codes
        """
        z_out = self.mlp(z_in)
        
        # Add skip connection
        if self.use_skip:
            if hasattr(self, 'skip_projection'):
                z_out = z_out + self.skip_projection(z_in)
            else:
                z_out = z_out + z_in
        
        return z_out


class NeuralOperatorDeep(nn.Module):
    """
    Deeper Neural Operator with residual blocks.
    
    Better for learning complex mappings between latent spaces.
    """
    
    def __init__(
        self,
        latent_dim_in=2048,
        latent_dim_out=2048,
        hidden_dim=2048,
        num_blocks=4,
        activation='relu',
        dropout=0.1,
    ):
        """
        Args:
            latent_dim_in: Input latent dimension
            latent_dim_out: Output latent dimension
            hidden_dim: Hidden dimension for all layers
            num_blocks: Number of residual blocks
            activation: Activation function
            dropout: Dropout probability
        """
        super().__init__()
        
        self.latent_dim_in = latent_dim_in
        self.latent_dim_out = latent_dim_out
        
        # Activation
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'swish':
            self.activation = nn.SiLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Input projection
        self.input_proj = nn.Linear(latent_dim_in, hidden_dim)
        
        # Residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, hidden_dim, self.activation, dropout)
            for _ in range(num_blocks)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, latent_dim_out)
        
        # Global skip connection
        if latent_dim_in != latent_dim_out:
            self.global_skip = nn.Linear(latent_dim_in, latent_dim_out)
        else:
            self.global_skip = None
    
    def forward(self, z_in):
        """
        Forward pass with residual blocks.
        
        Args:
            z_in: (batch_size, latent_dim_in)
            
        Returns:
            z_out: (batch_size, latent_dim_out)
        """
        # Input projection
        x = self.input_proj(z_in)
        x = self.activation(x)
        
        # Residual blocks
        for block in self.blocks:
            x = block(x)
        
        # Output projection
        z_out = self.output_proj(x)
        
        # Global skip connection
        if self.global_skip is not None:
            z_out = z_out + self.global_skip(z_in)
        else:
            z_out = z_out + z_in
        
        return z_out


class ResidualBlock(nn.Module):
    """Residual block with layer normalization"""
    
    def __init__(self, dim_in, dim_out, activation, dropout=0.1):
        super().__init__()
        
        self.fc1 = nn.Linear(dim_in, dim_out)
        self.ln1 = nn.LayerNorm(dim_out)
        self.activation = activation
        self.dropout = nn.Dropout(dropout)
        
        self.fc2 = nn.Linear(dim_out, dim_out)
        self.ln2 = nn.LayerNorm(dim_out)
        
        # Skip connection
        if dim_in != dim_out:
            self.skip = nn.Linear(dim_in, dim_out)
        else:
            self.skip = None
    
    def forward(self, x):
        """Forward pass through residual block"""
        identity = x
        
        # First layer
        out = self.fc1(x)
        out = self.ln1(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        # Second layer
        out = self.fc2(out)
        out = self.ln2(out)
        
        # Skip connection
        if self.skip is not None:
            identity = self.skip(identity)
        
        out = out + identity
        out = self.activation(out)
        
        return out