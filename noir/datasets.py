
from pathlib import Path
from PIL import Image


import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Dataset, Data
import json
from noir.utils import *


class ShenzhenSingleImageDataset(Dataset):
    """
    Shenzhen dataset for single image representation learning.
    
    supports:
    - Random sampling (num_points specified, use_regular_grid=False)
    - Regular grid sampling (use_regular_grid=True, regular_grid_resolution specified)
    - All pixels (num_points=None, use_regular_grid=False)
    """
    
    def __init__(
        self,
        path="/path/to/shenzhen",
        split="train",
        latent_dim=128,
        image_size=(200, 200),
        original_size=(512, 512),
        num_points=None,
        use_regular_grid=False,
        regular_grid_resolution=None,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
        use_mask=False,
        split_file=None,
    ):
        """
        Args:
            path: Path to Shenzhen dataset root (contains 'img' and 'mask' folders)
            split: 'train', 'val', or 'test'
            latent_dim: Dimension of latent codes
            image_size: (H, W) size to downsample images to
            original_size: (H, W) original image size
            num_points: Number of random points to sample (None = all pixels, ignored if use_regular_grid=True)
            use_regular_grid: If True, sample on regular grid instead of random (default: False)
            regular_grid_resolution: (H_grid, W_grid) grid resolution (required if use_regular_grid=True)
            train_ratio: Fraction of images for training (ignored if split_file provided)
            val_ratio: Fraction of images for validation (ignored if split_file provided)
            test_ratio: Fraction of images for testing (ignored if split_file provided)
            seed: Random seed for reproducible splits (ignored if split_file provided)
            use_mask: Whether to load segmentation masks
            split_file: Path to existing split JSON file. If None, creates new splits.
        """
        super().__init__()
        
        # Validate regular grid parameters
        if use_regular_grid and regular_grid_resolution is None:
            raise ValueError("regular_grid_resolution must be specified when use_regular_grid=True")
        if use_regular_grid and not isinstance(regular_grid_resolution, (tuple, list)):
            raise ValueError("regular_grid_resolution must be a tuple (H_grid, W_grid)")
        
        self.path = Path(path)
        self.split = split
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.original_size = original_size
        self.num_points = num_points
        self.use_regular_grid = use_regular_grid
        self.regular_grid_resolution = regular_grid_resolution
        self.seed = seed
        self.use_mask = use_mask
        self.split_file = split_file
        
        # Validate ratios (only used if split_file not provided)
        if split_file is None:
            assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
                "Ratios must sum to 1.0"
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        # Paths to img and mask folders
        self.img_dir = self.path / 'img'
        self.mask_dir = self.path / 'mask'
        
        if not self.img_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")
        
        if self.use_mask and not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")
        
        # Load images
        self.images, self.image_splits = self.load_images()
        
        # Save image splits to disk (only if not using existing split file)
        if self.split_file is None:
            self.save_image_splits()
        
        # Print sampling info
        if self.use_regular_grid:
            H_grid, W_grid = self.regular_grid_resolution
            print(f"  Sampling: Regular grid {H_grid}×{W_grid} = {H_grid * W_grid} points")
        elif self.num_points is not None:
            print(f"  Sampling: Random {self.num_points} points")
        else:
            H, W = self.image_size
            print(f"  Sampling: All pixels {H}×{W} = {H * W} points")
        
        print(f"✓ Loaded {len(self.images)} images for {self.split} set")
    
    def load_images(self):
        """Load Shenzhen images for specified split"""
        
        # Get all PNG files in img directory
        all_image_files = sorted(list(self.img_dir.glob('*.png')))
        
        if len(all_image_files) == 0:
            raise FileNotFoundError(f"No PNG files found in {self.img_dir}")
        
        # ==================
        # LOAD OR CREATE IMAGE SPLITS
        # ==================
        if self.split_file is not None:
            # Load existing split file
            split_path = Path(self.split_file)
            if not split_path.is_absolute():
                split_path = self.path / split_path
            
            if not split_path.exists():
                raise FileNotFoundError(f"Split file not found: {split_path}")
            
            print(f"Loading image splits from: {split_path}")
            with open(split_path, 'r') as f:
                split_data = json.load(f)
            
            if 'image_splits' in split_data:
                image_splits = split_data['image_splits']
                print(f"  Loaded split with metadata:")
                if 'seed' in split_data:
                    print(f"    Original seed: {split_data['seed']}")
            else:
                image_splits = split_data
            
            # Verify split exists
            if self.split not in image_splits:
                raise ValueError(f"Split '{self.split}' not found in split file")
            
            # Get image filenames for this split
            split_image_names = image_splits[self.split]
            image_files = [self.img_dir / name for name in split_image_names]
            
            # Verify all image files exist
            missing = [name for name in split_image_names 
                      if not (self.img_dir / name).exists()]
            if missing:
                print(f"Warning: {len(missing)} images from split file not found:")
                for name in missing[:5]:
                    print(f"  - {name}")
                if len(missing) > 5:
                    print(f"  ... and {len(missing) - 5} more")
            
            # Filter to existing files
            image_files = [f for f in image_files if f.exists()]
            
            n_train = len(image_splits.get('train', []))
            n_val = len(image_splits.get('val', []))
            n_test = len(image_splits.get('test', []))
            n_total = n_train + n_val + n_test
            
        else:
            # Create new splits
            n_total = len(all_image_files)
            n_train = int(self.train_ratio * n_total)
            n_val = int(self.val_ratio * n_total)
            n_test = n_total - n_train - n_val
            
            # Shuffle with fixed seed
            rng = np.random.RandomState(self.seed)
            indices = np.arange(n_total)
            rng.shuffle(indices)
            
            # Split indices
            train_indices = indices[:n_train]
            val_indices = indices[n_train:n_train + n_val]
            test_indices = indices[n_train + n_val:]
            
            # Store image splits (filenames only)
            image_splits = {
                'train': [all_image_files[i].name for i in train_indices],
                'val': [all_image_files[i].name for i in val_indices],
                'test': [all_image_files[i].name for i in test_indices],
            }
            
            # Select files for this split
            if self.split == "train":
                split_indices = train_indices
            elif self.split == "val":
                split_indices = val_indices
            elif self.split == "test":
                split_indices = test_indices
            else:
                raise ValueError(f"Invalid split: {self.split}")
            
            image_files = [all_image_files[i] for i in split_indices]
        
        print(f"\nLoading {self.split} set: {len(image_files)} images")
        print(f"  Total images: {n_total}")
        print(f"  Train: {n_train} ({n_train/n_total*100:.1f}%)")
        print(f"  Val: {n_val} ({n_val/n_total*100:.1f}%)")
        print(f"  Test: {n_test} ({n_test/n_total*100:.1f}%)")
        
        images = {}
        
        for idx, img_file in enumerate(image_files):
            try:
                # Load image
                img = Image.open(img_file).convert('L')
                img_data = np.array(img, dtype=np.float32)
                
                # Verify original size
                if img_data.shape != self.original_size:
                    print(f"Warning: {img_file.name} has size {img_data.shape}, expected {self.original_size}")
                
                # Downsample to target size
                if img_data.shape != self.image_size:
                    img_pil = Image.fromarray(img_data)
                    img_pil = img_pil.resize(
                        (self.image_size[1], self.image_size[0]),
                        Image.BILINEAR
                    )
                    img_data = np.array(img_pil, dtype=np.float32)
                
                # Normalize to [0, 1]
                if img_data.max() > img_data.min():
                    img_data = (img_data - img_data.min()) / (img_data.max() - img_data.min())
                else:
                    img_data = np.zeros_like(img_data)
                
                # Apply resolution degradation if using regular grid
                if self.use_regular_grid and self.regular_grid_resolution is not None:
                    # Get grid size (handle both int and tuple)
                    if isinstance(self.regular_grid_resolution, int):
                        grid_size = self.regular_grid_resolution
                    else:
                        grid_size = min(self.regular_grid_resolution)  # Use smaller dimension
                    
                    # Degrade resolution
                    img_data = degrade_resolution(img_data, grid_size)
                
                # Load mask if requested
                mask_data = None
                if self.use_mask:
                    mask_file = self.mask_dir / img_file.name
                    if mask_file.exists():
                        mask = Image.open(mask_file).convert('L')
                        mask_data = np.array(mask, dtype=np.float32)
                        
                        # Downsample mask
                        if mask_data.shape != self.image_size:
                            mask_pil = Image.fromarray(mask_data)
                            mask_pil = mask_pil.resize(
                                (self.image_size[1], self.image_size[0]),
                                Image.NEAREST
                            )
                            mask_data = np.array(mask_pil, dtype=np.float32)
                        
                        # Normalize mask to [0, 1]
                        if mask_data.max() > mask_data.min():
                            mask_data = (mask_data - mask_data.min()) / (mask_data.max() - mask_data.min())
                    else:
                        print(f"Warning: Mask not found for {img_file.name}")
                
                # Convert to torch
                img_tensor = torch.from_numpy(img_data).float()
                
                # Create coordinate grid
                H, W = self.image_size
                y_coords = torch.linspace(0, 1, H)
                x_coords = torch.linspace(0, 1, W)
                grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
                
                # Flatten
                pos = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=-1)
                intensities = img_tensor.flatten()
                
                # Create Data object
                data = Data(pos=pos)
                data.intensities = intensities.unsqueeze(-1)
                
                # Add mask if available
                if mask_data is not None:
                    mask_tensor = torch.from_numpy(mask_data).float()
                    data.mask = mask_tensor.flatten().unsqueeze(-1)
                
                # Initialize latent codes
                data.z = torch.zeros(1, self.latent_dim)
                data.image_shape = torch.tensor([H, W])
                data.image_name = img_file.stem
                
                images[idx] = data
                
            except Exception as e:
                print(f"Error loading {img_file.name}: {e}")
                continue
        
        return images, image_splits
    
    def save_image_splits(self):
        """Save image split information to JSON file"""
        split_file = self.path / f'image_splits_seed{self.seed}.json'
        
        if not split_file.exists():
            split_data = {
                'image_splits': self.image_splits,
                'seed': self.seed,
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'test_ratio': self.test_ratio,
            }
            with open(split_file, 'w') as f:
                json.dump(split_data, f, indent=2)
            print(f"\n✓ Saved image splits to: {split_file}")
        else:
            with open(split_file, 'r') as f:
                existing_splits = json.load(f)
            
            # Compare splits
            existing_image_splits = existing_splits.get('image_splits', existing_splits)
            if existing_image_splits != self.image_splits:
                print(f"\nWarning: Existing split file differs from current splits!")
            else:
                print(f"\n✓ Using existing image splits from: {split_file}")
    
    def get_image_names(self):
        """Get list of image names in this split"""
        return self.image_splits[self.split]
    
    def len(self):
        return len(self.images)
    
    def __len__(self): 
        return len(self.images)
    
    def get(self, key):
        data = self.images[key].clone()
        
        N = data.pos.shape[0]
        H, W = data.image_shape.tolist()
        
        # Choose sampling strategy
        if self.use_regular_grid:
            # Regular grid: image is already degraded, sample randomly from it
            if self.num_points is not None and self.num_points < N:
                indices = torch.randperm(N)[:self.num_points]
            else:
                indices = torch.arange(N)  # All pixels from degraded image
        elif self.num_points is not None and self.num_points < N:
            # Random sampling (original behavior)
            indices = torch.randperm(N)[:self.num_points]
        else:
            # All points (original behavior)
            indices = torch.arange(N)
        
        graph = Data()
        graph.pos = data.pos[indices]
        graph.intensities = data.intensities[indices]
        graph.images = graph.intensities
        
        if hasattr(data, 'mask'):
            graph.mask = data.mask[indices]
        
        graph.z = data.z
        graph.modulations = torch.zeros(1, self.latent_dim)
        graph.image_shape = data.image_shape
        graph.image_name = data.image_name
        
        # Store sampling metadata
        if self.use_regular_grid:
            graph.sampling_mode = 'degraded_grid_random'  # Degraded on grid, sampled randomly
            if isinstance(self.regular_grid_resolution, int):
                grid_size = self.regular_grid_resolution
            else:
                grid_size = min(self.regular_grid_resolution)
            graph.grid_resolution = torch.tensor([grid_size, grid_size])
            graph.num_sampled = len(indices)
        elif self.num_points is not None:
            graph.sampling_mode = 'random'
            graph.num_sampled = len(indices)
        else:
            graph.sampling_mode = 'full'
        
        return (graph, key)
    
    def __getitem__(self, idx):
        return self.get(idx)
    
    def set_code(self, z_values, key="z"):
        z_values = z_values.cpu().detach()
        n_images = len(self.images)
        
        if z_values.shape[0] != n_images:
            print(f"Warning: Expected {n_images} codes, got {z_values.shape[0]}")
            return
        
        for idx in range(n_images):
            self.images[idx].z = z_values[idx].unsqueeze(0)


class ShenzhenSegmentationDataset(Dataset):
    """
    Shenzhen segmentation dataset for single image representation learning.
    
    NOW SUPPORTS regular grid sampling (same as ShenzhenSingleImageDataset).
    """
    
    def __init__(
        self,
        path="/path/to/shenzhen",
        split="train",
        latent_dim=128,
        image_size=(200, 200),
        original_size=(512, 512),
        num_points=None,
        use_regular_grid=False,
        regular_grid_resolution=None,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
        n_classes=2,
        split_file=None,
    ):
        """
        [Same args as ShenzhenSingleImageDataset, with n_classes added]
        """
        super().__init__()
        
        # Validate regular grid parameters
        if use_regular_grid and regular_grid_resolution is None:
            raise ValueError("regular_grid_resolution must be specified when use_regular_grid=True")
        
        self.path = Path(path)
        self.split = split
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.original_size = original_size
        self.num_points = num_points
        self.use_regular_grid = use_regular_grid
        self.regular_grid_resolution = regular_grid_resolution
        self.seed = seed
        self.n_classes = n_classes
        self.split_file = split_file
        
        # Validate ratios (only used if split_file not provided)
        if split_file is None:
            assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
                "Ratios must sum to 1.0"
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        # Paths
        self.img_dir = self.path / 'img'
        self.mask_dir = self.path / 'mask'
        
        if not self.img_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")
        
        # Load segmentation masks
        self.images, self.image_splits = self.load_segmentations()
        
        # Save image splits to disk (only if not using existing split file)
        if self.split_file is None:
            self.save_image_splits()
        
        # Print sampling info
        if self.use_regular_grid:
            H_grid, W_grid = self.regular_grid_resolution
            print(f"  Sampling: Regular grid {H_grid}×{W_grid} = {H_grid * W_grid} points")
        elif self.num_points is not None:
            print(f"  Sampling: Random {self.num_points} points")
        else:
            H, W = self.image_size
            print(f"  Sampling: All pixels {H}×{W} = {H * W} points")
        
        print(f"✓ Loaded {len(self.images)} segmentation masks for {self.split} set")
    
    def load_segmentations(self):
        """Load Shenzhen segmentation masks for specified split"""
        
        # Get all PNG files in mask directory
        all_mask_files = sorted(list(self.mask_dir.glob('*.png')))
        
        if len(all_mask_files) == 0:
            raise FileNotFoundError(f"No PNG files found in {self.mask_dir}")
        
        # Filter to only include masks that have corresponding images
        valid_mask_files = []
        for mask_file in all_mask_files:
            img_file = self.img_dir / mask_file.name
            if img_file.exists():
                valid_mask_files.append(mask_file)
            else:
                print(f"Warning: No corresponding image for {mask_file.name}, skipping")
        
        all_mask_files = valid_mask_files
        
        # ==================
        # LOAD OR CREATE IMAGE SPLITS
        # ==================
        if self.split_file is not None:
            # Load existing split file
            split_path = Path(self.split_file)
            if not split_path.is_absolute():
                split_path = self.path / split_path
            
            if not split_path.exists():
                raise FileNotFoundError(f"Split file not found: {split_path}")
            
            print(f"Loading image splits from: {split_path}")
            with open(split_path, 'r') as f:
                split_data = json.load(f)
            
            if 'image_splits' in split_data:
                image_splits = split_data['image_splits']
            else:
                image_splits = split_data
            
            if self.split not in image_splits:
                raise ValueError(f"Split '{self.split}' not found in split file")
            
            # Get mask filenames for this split
            split_image_names = image_splits[self.split]
            mask_files = [self.mask_dir / name for name in split_image_names]
            
            # Filter to existing files
            mask_files = [f for f in mask_files if f.exists()]
            
            n_train = len(image_splits.get('train', []))
            n_val = len(image_splits.get('val', []))
            n_test = len(image_splits.get('test', []))
            n_total = n_train + n_val + n_test
            
        else:
            # Create new splits
            n_total = len(all_mask_files)
            n_train = int(self.train_ratio * n_total)
            n_val = int(self.val_ratio * n_total)
            n_test = n_total - n_train - n_val
            
            # Shuffle with fixed seed
            rng = np.random.RandomState(self.seed)
            indices = np.arange(n_total)
            rng.shuffle(indices)
            
            # Split indices
            train_indices = indices[:n_train]
            val_indices = indices[n_train:n_train + n_val]
            test_indices = indices[n_train + n_val:]
            
            # Store image splits (filenames only)
            image_splits = {
                'train': [all_mask_files[i].name for i in train_indices],
                'val': [all_mask_files[i].name for i in val_indices],
                'test': [all_mask_files[i].name for i in test_indices],
            }
            
            # Select files for this split
            if self.split == "train":
                split_indices = train_indices
            elif self.split == "val":
                split_indices = val_indices
            elif self.split == "test":
                split_indices = test_indices
            else:
                raise ValueError(f"Invalid split: {self.split}")
            
            mask_files = [all_mask_files[i] for i in split_indices]
        
        print(f"\nLoading {self.split} segmentation set: {len(mask_files)} masks")
        print(f"  Total masks: {n_total}")
        print(f"  Train: {n_train} ({n_train/n_total*100:.1f}%)")
        print(f"  Val: {n_val} ({n_val/n_total*100:.1f}%)")
        print(f"  Test: {n_test} ({n_test/n_total*100:.1f}%)")
        
        images = {}
        
        for idx, mask_file in enumerate(mask_files):
            try:
                # Load segmentation mask
                mask = Image.open(mask_file).convert('L')
                seg_data = np.array(mask, dtype=np.int32)
                
                # Verify original size
                if seg_data.shape != self.original_size:
                    print(f"Warning: {mask_file.name} has size {seg_data.shape}")
                
                # Downsample to target size using nearest neighbor
                if seg_data.shape != self.image_size:
                    mask_pil = Image.fromarray(seg_data.astype(np.uint8))
                    mask_pil = mask_pil.resize(
                        (self.image_size[1], self.image_size[0]),
                        Image.NEAREST
                    )
                    seg_data = np.array(mask_pil, dtype=np.int32)
                
                # Binarize the mask
                seg_data = (seg_data > 0).astype(np.int32)
                
                # Verify labels are in valid range
                unique_labels = np.unique(seg_data)
                if not all(label < self.n_classes for label in unique_labels):
                    seg_data = np.clip(seg_data, 0, self.n_classes - 1)
                
                # Apply resolution degradation if using regular grid
                # For segmentation, we need to degrade then re-binarize
                if self.use_regular_grid and self.regular_grid_resolution is not None:
                    # Get grid size
                    if isinstance(self.regular_grid_resolution, int):
                        grid_size = self.regular_grid_resolution
                    else:
                        grid_size = min(self.regular_grid_resolution)
                    
                    # Convert to float for degradation
                    seg_data_float = seg_data.astype(np.float32)
                    
                    # Degrade resolution
                    seg_data_degraded = degrade_resolution(seg_data_float, grid_size)
                    
                    # Re-binarize (threshold at 0.5)
                    seg_data = (seg_data_degraded > 0.5).astype(np.int32)
                
                # Convert to torch
                seg_tensor = torch.from_numpy(seg_data).long()
                
                # Create coordinate grid
                H, W = self.image_size
                y_coords = torch.linspace(0, 1, H)
                x_coords = torch.linspace(0, 1, W)
                grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
                
                # Flatten
                pos = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=-1)
                labels = seg_tensor.flatten()
                
                # Convert labels to one-hot encoding
                seg_onehot = F.one_hot(labels, num_classes=self.n_classes).float()
                
                # Create Data object
                data = Data(pos=pos)
                data.segmentation = seg_onehot
                data.labels = labels
                data.z = torch.zeros(1, self.latent_dim)
                data.image_shape = torch.tensor([H, W])
                data.mask_name = mask_file.stem
                
                images[idx] = data
                
            except Exception as e:
                print(f"Error loading {mask_file.name}: {e}")
                continue
        
        return images, image_splits
    
    def save_image_splits(self):
        """Save image split information to JSON file"""
        split_file = self.path / f'image_splits_seed{self.seed}.json'
        
        if not split_file.exists():
            split_data = {
                'image_splits': self.image_splits,
                'seed': self.seed,
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'test_ratio': self.test_ratio,
            }
            with open(split_file, 'w') as f:
                json.dump(split_data, f, indent=2)
            print(f"\n✓ Saved image splits to: {split_file}")
        else:
            print(f"\n✓ Using existing image splits from: {split_file}")
    
    def get_image_names(self):
        """Get list of image names in this split"""
        return self.image_splits[self.split]
    
    def len(self):
        return len(self.images)

    def __len__(self): 
        return len(self.images)
    
    def get(self, key):
        data = self.images[key].clone()
        
        N = data.pos.shape[0]
        H, W = data.image_shape.tolist()
        
        # Choose sampling strategy (same logic as SingleImageDataset)
        if self.use_regular_grid:
            # Regular grid: mask is already degraded, sample randomly from it
            if self.num_points is not None and self.num_points < N:
                indices = torch.randperm(N)[:self.num_points]
            else:
                indices = torch.arange(N)  # All pixels from degraded mask
        elif self.num_points is not None and self.num_points < N:
            # Random sampling (original behavior)
            indices = torch.randperm(N)[:self.num_points]
        else:
            # All points (original behavior)
            indices = torch.arange(N)
        
        graph = Data()
        graph.pos = data.pos[indices]
        graph.segmentation = data.segmentation[indices]
        graph.images = graph.segmentation
        graph.labels = data.labels[indices]
        graph.z = data.z
        graph.modulations = torch.zeros(1, self.latent_dim)
        graph.image_shape = data.image_shape
        graph.mask_name = data.mask_name
        
        # Store sampling metadata
        if self.use_regular_grid:
            graph.sampling_mode = 'degraded_grid_random'  # Degraded on grid, sampled randomly
            if isinstance(self.regular_grid_resolution, int):
                grid_size = self.regular_grid_resolution
            else:
                grid_size = min(self.regular_grid_resolution)
            graph.grid_resolution = torch.tensor([grid_size, grid_size])
            graph.num_sampled = len(indices)
        elif self.num_points is not None:
            graph.sampling_mode = 'random'
            graph.num_sampled = len(indices)
        else:
            graph.sampling_mode = 'full'
        
        return (graph, key)
    
    def __getitem__(self, idx):
        return self.get(idx)
    
    def set_code(self, z_values, key="z"):
        z_values = z_values.cpu().detach()
        n_images = len(self.images)
        
        if z_values.shape[0] != n_images:
            print(f"Warning: Expected {n_images} codes, got {z_values.shape[0]}")
            return
        
        for idx in range(n_images):
            self.images[idx].z = z_values[idx].unsqueeze(0)


class ShenzhenPairedDataset(Dataset):
    """
    Shenzhen paired dataset for neural operator training.
    
    NOW SUPPORTS regular grid sampling - ensures BOTH image and mask use SAME grid points.
    """
    
    def __init__(
        self,
        path="/path/to/shenzhen",
        split="train",
        latent_dim_in=1024,
        latent_dim_out=1024,
        image_size=(200, 200),
        original_size=(512, 512),
        num_points=None,
        use_regular_grid=False,
        regular_grid_resolution=None,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
        n_classes=2,
        split_file=None,
    ):
        """
        [All previous args plus regular grid sampling params]
        """
        super().__init__()
        
        self.path = Path(path)
        self.split = split
        self.latent_dim_in = latent_dim_in
        self.latent_dim_out = latent_dim_out
        self.image_size = image_size
        self.original_size = original_size
        self.num_points = num_points
        self.use_regular_grid = use_regular_grid
        self.regular_grid_resolution = regular_grid_resolution
        self.n_classes = n_classes
        self.seed = seed
        self.split_file = split_file
        
        print(f"\n{'='*70}")
        print(f"Initializing ShenzhenPairedDataset ({split} split)")
        print(f"{'='*70}")
        
        # ==================
        # CREATE IMAGE DATASET
        # ==================
        print(f"\n[1/2] Loading Image Dataset...")
        
        self.image_dataset = ShenzhenSingleImageDataset(
            path=path,
            split=split,
            latent_dim=latent_dim_in,
            image_size=image_size,
            original_size=original_size,
            num_points=None,  # We'll handle sampling in __getitem__
            use_regular_grid=use_regular_grid, 
            regular_grid_resolution=regular_grid_resolution, 
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            use_mask=False,
            split_file=split_file,
        )
        
        # ==================
        # CREATE SEGMENTATION DATASET
        # ==================
        print(f"\n[2/2] Loading Segmentation Dataset...")
        
        # Use the SAME split file
        if split_file is None:
            auto_split_file = self.path / f'image_splits_seed{seed}.json'
        else:
            auto_split_file = split_file
        
        self.segmentation_dataset = ShenzhenSegmentationDataset(
            path=path,
            split=split,
            latent_dim=latent_dim_out,
            image_size=image_size,
            original_size=original_size,
            num_points=None,  # We'll handle sampling in __getitem__
            use_regular_grid=use_regular_grid, 
            regular_grid_resolution=regular_grid_resolution,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            n_classes=n_classes,
            split_file=auto_split_file,
        )
        
        # ==================
        # CREATE PAIR MAPPING
        # ==================
        n_images = len(self.image_dataset)
        n_segs = len(self.segmentation_dataset)
        
        if n_images != n_segs:
            print(f"\nWarning: Mismatch in dataset sizes!")
            print(f"  Images: {n_images}")
            print(f"  Masks: {n_segs}")
            print(f"  Using minimum: {min(n_images, n_segs)} pairs")
            n_pairs = min(n_images, n_segs)
        else:
            n_pairs = n_images
        
        # Create simple 1:1 mapping
        self.valid_pairs = [(i, i) for i in range(n_pairs)]
        
        print(f"\n✓ Paired Dataset Summary:")
        print(f"  Images: {n_images}")
        print(f"  Masks: {n_segs}")
        print(f"  Valid pairs: {len(self.valid_pairs)}")
        
        if len(self.valid_pairs) == 0:
            raise ValueError(f"No valid pairs found in {split} split!")
        
        print(f"\n{'='*70}")
        print(f"✓ ShenzhenPairedDataset Ready")
        print(f"{'='*70}\n")
    
    def len(self):
        return len(self.valid_pairs)
    
    def __len__(self): 
        return len(self.valid_pairs)
    
    def get(self, idx):
        """
        Get paired sample - BOTH use SAME sampling (critical for alignment!).
        """
        img_idx, seg_idx = self.valid_pairs[idx]
        
        # Get graphs (they use same sampling params set in __init__)
        img_graph, _ = self.image_dataset.get(img_idx)
        seg_graph, _ = self.segmentation_dataset.get(seg_idx)
        

        # Create input graph
        input_graph = Data()
        input_graph.pos = img_graph.pos
        input_graph.images = img_graph.intensities
        input_graph.modulations = torch.zeros(1, self.latent_dim_in)
        input_graph.image_shape = img_graph.image_shape
        input_graph.filename = img_graph.image_name
        
        # Copy sampling metadata
        if hasattr(img_graph, 'sampling_mode'):
            input_graph.sampling_mode = img_graph.sampling_mode
        if hasattr(img_graph, 'grid_resolution'):
            input_graph.grid_resolution = img_graph.grid_resolution
        
        # Create output graph
        output_graph = Data()
        output_graph.pos = seg_graph.pos
        output_graph.images = seg_graph.segmentation
        output_graph.labels = seg_graph.labels
        output_graph.modulations = torch.zeros(1, self.latent_dim_out)
        output_graph.image_shape = seg_graph.image_shape
        output_graph.filename = seg_graph.mask_name
        
        # Copy sampling metadata
        if hasattr(seg_graph, 'sampling_mode'):
            output_graph.sampling_mode = seg_graph.sampling_mode
        if hasattr(seg_graph, 'grid_resolution'):
            output_graph.grid_resolution = seg_graph.grid_resolution
        
        return (input_graph, output_graph, idx)
    
    def __getitem__(self, idx):
        return self.get(idx)
    
    def get_image_names(self):
        """Get list of image names in this split's valid pairs"""
        names = []
        for img_idx, seg_idx in self.valid_pairs:
            img_graph, _ = self.image_dataset.get(img_idx)
            names.append(img_graph.image_name)
        return names
