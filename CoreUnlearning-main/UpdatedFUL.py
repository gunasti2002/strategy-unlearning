"""
Image Analysis with Federated Unlearning and Selective Data Removal
Author: Saeed Iqbal
Date: 2025
GitHub Repository: CoreUnlearning
"""

import os
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_seed(seed: int = 42):
    """Set random seeds for all libraries"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ==================== DATA HANDLING MODULE ====================

class ImageDatasetManager:
    """Manages dataset loading, preprocessing, and partitioning"""
    
    def __init__(self, data_root: str, img_size: Tuple[int, int] = (224, 224)):
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.classes = None
        self.class_to_idx = None
        
        # Enhanced augmentation for training
        self.train_transform = T.Compose([
            T.Resize(self.img_size),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Simpler transform for validation
        self.val_transform = T.Compose([
            T.Resize(self.img_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def load_datasets(self) -> Tuple[Dataset, Dataset]:
        """Load training and validation datasets"""
        train_dir = self.data_root / 'train'
        val_dir = self.data_root / 'val'
        
        # Custom dataset class for more control
        train_dataset = CustomImageDataset(train_dir, transform=self.train_transform)
        val_dataset = CustomImageDataset(val_dir, transform=self.val_transform)
        
        self.classes = train_dataset.classes
        self.class_to_idx = train_dataset.class_to_idx
        
        print(f"Dataset loaded: {len(train_dataset)} training, {len(val_dataset)} validation samples")
        print(f"Classes: {self.classes}")
        
        return train_dataset, val_dataset

class CustomImageDataset(Dataset):
    """Custom dataset with metadata tracking"""
    
    def __init__(self, root_dir: Path, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Collect all images with their paths
        self.samples = []
        self.classes = sorted([d.name for d in root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        for class_name in self.classes:
            class_dir = root_dir / class_name
            class_idx = self.class_to_idx[class_name]
            
            for img_path in class_dir.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.samples.append((img_path, class_idx))
                    
        # Create metadata for tracking
        self.metadata = {
            'paths': [str(s[0]) for s in self.samples],
            'labels': [s[1] for s in self.samples],
            'filenames': [s[0].name for s in self.samples]
        }
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label, str(img_path)
    
    def get_filename_by_index(self, idx: int) -> str:
        """Get filename by dataset index"""
        return Path(self.samples[idx][0]).name

# ==================== FEDERATED PARTITIONING ====================

class FederatedPartitioner:
    """Implements federated data partitioning with overlap control"""
    
    def __init__(self, dataset: Dataset, num_clients: int = 5, 
                 overlap_ratio: float = 0.2, label_balance: bool = True):
        self.dataset = dataset
        self.num_clients = num_clients
        self.overlap_ratio = overlap_ratio
        self.label_balance = label_balance
        
    def partition_data(self) -> List[List[int]]:
        """Partition data into federated clients"""
        n_samples = len(self.dataset)
        indices = list(range(n_samples))
        
        if self.label_balance:
            # Group indices by class for balanced distribution
            class_indices = {}
            for idx in range(n_samples):
                _, label, _ = self.dataset[idx]
                if label not in class_indices:
                    class_indices[label] = []
                class_indices[label].append(idx)
            
            # Shuffle each class's indices
            for label in class_indices:
                random.shuffle(class_indices[label])
            
            # Distribute samples from each class to clients
            client_indices = [[] for _ in range(self.num_clients)]
            for label, label_indices in class_indices.items():
                # Split indices for this class among clients
                split_size = len(label_indices) // self.num_clients
                for client_id in range(self.num_clients):
                    start_idx = client_id * split_size
                    end_idx = (client_id + 1) * split_size if client_id < self.num_clients - 1 else len(label_indices)
                    client_indices[client_id].extend(label_indices[start_idx:end_idx])
            
            # Shuffle each client's indices
            for i in range(self.num_clients):
                random.shuffle(client_indices[i])
                
        else:
            # Simple random partitioning
            random.shuffle(indices)
            client_size = n_samples // self.num_clients
            client_indices = [
                indices[i * client_size:(i + 1) * client_size] 
                for i in range(self.num_clients)
            ]
        
        return client_indices
    
    def create_overlapping_partitions(self, partitions: List[List[int]]) -> List[List[int]]:
        """Create overlapping partitions between clients"""
        if self.overlap_ratio <= 0:
            return partitions
        
        overlapped_partitions = []
        n_clients = len(partitions)
        
        for i in range(n_clients):
            current_partition = partitions[i].copy()
            
            # Add overlap from neighboring clients
            left_neighbor = (i - 1) % n_clients
            right_neighbor = (i + 1) % n_clients
            
            overlap_size = int(len(partitions[i]) * self.overlap_ratio)
            
            # Add samples from left neighbor
            if overlap_size > 0 and len(partitions[left_neighbor]) > overlap_size:
                overlap_indices = random.sample(partitions[left_neighbor], overlap_size)
                current_partition.extend(overlap_indices)
            
            # Add samples from right neighbor
            if overlap_size > 0 and len(partitions[right_neighbor]) > overlap_size:
                overlap_indices = random.sample(partitions[right_neighbor], overlap_size)
                current_partition.extend(overlap_indices)
            
            overlapped_partitions.append(list(set(current_partition)))  # Remove duplicates
        
        return overlapped_partitions

# ==================== SELECTIVE DATA REMOVAL ====================

class DataRemovalManager:
    """Manages selective removal of data points for unlearning"""
    
    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.filename_to_idx = self._build_filename_index()
    
    def _build_filename_index(self) -> Dict[str, int]:
        """Build index mapping filenames to dataset indices"""
        filename_to_idx = {}
        for idx in range(len(self.dataset)):
            filename = self.dataset.get_filename_by_index(idx)
            filename_to_idx[filename] = idx
        return filename_to_idx
    
    def identify_removal_indices(self, filenames: List[str]) -> List[int]:
        """Find dataset indices for files to remove"""
        removal_indices = []
        for filename in filenames:
            if filename in self.filename_to_idx:
                removal_indices.append(self.filename_to_idx[filename])
            else:
                print(f"Warning: File {filename} not found in dataset")
        return removal_indices
    
    def remove_from_partitions(self, partitions: List[List[int]], 
                               removal_indices: List[int]) -> List[List[int]]:
        """Remove specified indices from all partitions"""
        cleaned_partitions = []
        for partition in partitions:
            cleaned_partition = [idx for idx in partition if idx not in removal_indices]
            cleaned_partitions.append(cleaned_partition)
        return cleaned_partitions

# ==================== NEURAL NETWORK ARCHITECTURE ====================

class EfficientImageClassifier(nn.Module):
    """Efficient CNN classifier with transfer learning support"""
    
    def __init__(self, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        
        # Use EfficientNet backbone
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Freeze early layers for transfer learning
        if pretrained:
            for param in self.backbone.parameters():
                param.requires_grad = False
            
            # Unfreeze later layers
            for param in self.backbone.features[-3:].parameters():
                param.requires_grad = True
        
        # Replace classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

# ==================== FEDERATED TRAINING ====================

class FederatedTrainer:
    """Orchestrates federated training with multiple clients"""
    
    def __init__(self, model_class, num_classes: int, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        self.global_model = model_class(num_classes=num_classes).to(self.device)
        self.client_models = []
        self.criterion = nn.CrossEntropyLoss()
        
    def initialize_clients(self, num_clients: int):
        """Initialize client models"""
        self.client_models = [
            type(self.global_model)(num_classes=self.global_model.backbone.classifier[-1].out_features)
            .to(self.device)
            for _ in range(num_clients)
        ]
    
    def train_client(self, client_id: int, train_loader: DataLoader, 
                     epochs: int = 3, lr: float = 0.001) -> Dict:
        """Train a single client model"""
        model = self.client_models[client_id]
        model.train()
        
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        client_metrics = {'loss': [], 'accuracy': []}
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, (inputs, labels, _) in enumerate(train_loader):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            
            scheduler.step()
            
            avg_loss = epoch_loss / len(train_loader)
            accuracy = 100. * correct / total
            
            client_metrics['loss'].append(avg_loss)
            client_metrics['accuracy'].append(accuracy)
        
        return client_metrics
    
    def aggregate_models(self, aggregation_method: str = 'fedavg'):
        """Aggregate client models to update global model"""
        if aggregation_method == 'fedavg':
            # Federated Averaging
            global_dict = self.global_model.state_dict()
            
            for key in global_dict.keys():
                if global_dict[key].dtype != torch.int64:  # Skip non-trainable parameters
                    global_dict[key] = torch.stack(
                        [client_model.state_dict()[key].float() for client_model in self.client_models], 0
                    ).mean(0)
            
            self.global_model.load_state_dict(global_dict)
            
            # Update client models with aggregated weights
            for client_model in self.client_models:
                client_model.load_state_dict(self.global_model.state_dict())

# ==================== MAIN PIPELINE ====================

def main():
    """Main execution pipeline"""
    
    # Configuration
    CONFIG = {
        'data_path': '/home/phd/datasets/',  # Update this path
        'num_clients': 5,
        'overlap_ratio': 0.15,
        'batch_size': 16,
        'client_epochs': 2,
        'global_rounds': 8,
        'learning_rate': 0.001,
        'files_to_remove': ["image79.JPG", "image38.JPG", "image15.JPG"]
    }
    
    print("=" * 60)
    print("FEDERATED IMAGE CLASSIFICATION WITH SELECTIVE UNLEARNING")
    print("=" * 60)
    
    # Phase 1: Data Loading and Preparation
    print("\nPhase 1: Loading and preparing datasets...")
    data_manager = ImageDatasetManager(CONFIG['data_path'])
    train_dataset, val_dataset = data_manager.load_datasets()
    
    # Phase 2: Federated Partitioning
    print("\nPhase 2: Creating federated partitions...")
    partitioner = FederatedPartitioner(
        train_dataset, 
        num_clients=CONFIG['num_clients'],
        overlap_ratio=CONFIG['overlap_ratio']
    )
    
    initial_partitions = partitioner.partition_data()
    overlapped_partitions = partitioner.create_overlapping_partitions(initial_partitions)
    
    # Phase 3: Selective Data Removal
    print("\nPhase 3: Applying selective data removal...")
    removal_manager = DataRemovalManager(train_dataset)
    removal_indices = removal_manager.identify_removal_indices(CONFIG['files_to_remove'])
    
    if removal_indices:
        print(f"Removing {len(removal_indices)} specified files")
        cleaned_partitions = removal_manager.remove_from_partitions(
            overlapped_partitions, removal_indices
        )
    else:
        cleaned_partitions = overlapped_partitions
    
    # Phase 4: Federated Training Setup
    print("\nPhase 4: Setting up federated training...")
    num_classes = len(train_dataset.classes)
    trainer = FederatedTrainer(EfficientImageClassifier, num_classes)
    trainer.initialize_clients(CONFIG['num_clients'])
    
    # Training metrics storage
    global_metrics = {
        'round': [],
        'train_loss': [],
        'val_accuracy': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': []
    }
    
    # Phase 5: Federated Training Rounds
    print("\nPhase 5: Starting federated training rounds...")
    
    for round_num in range(CONFIG['global_rounds']):
        print(f"\n--- Global Round {round_num + 1}/{CONFIG['global_rounds']} ---")
        
        # Client training
        client_metrics_summary = []
        for client_id in range(CONFIG['num_clients']):
            print(f"  Training Client {client_id + 1}...")
            
            # Create data loader for this client
            client_sampler = SubsetRandomSampler(cleaned_partitions[client_id])
            client_loader = DataLoader(
                train_dataset, 
                batch_size=CONFIG['batch_size'],
                sampler=client_sampler,
                num_workers=2
            )
            
            # Train client
            metrics = trainer.train_client(
                client_id, 
                client_loader,
                epochs=CONFIG['client_epochs'],
                lr=CONFIG['learning_rate']
            )
            client_metrics_summary.append(metrics)
        
        # Model aggregation
        trainer.aggregate_models()
        
        # Global model evaluation
        trainer.global_model.eval()
        val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
        
        all_preds = []
        all_labels = []
        val_loss = 0.0
        
        with torch.no_grad():
            for inputs, labels, _ in val_loader:
                inputs, labels = inputs.to(trainer.device), labels.to(trainer.device)
                outputs = trainer.global_model(inputs)
                loss = trainer.criterion(outputs, labels)
                val_loss += loss.item()
                
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        val_acc = accuracy_score(all_labels, all_preds)
        val_prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_rec = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        
        # Store metrics
        global_metrics['round'].append(round_num + 1)
        global_metrics['train_loss'].append(np.mean([m['loss'][-1] for m in client_metrics_summary]))
        global_metrics['val_accuracy'].append(val_acc)
        global_metrics['val_precision'].append(val_prec)
        global_metrics['val_recall'].append(val_rec)
        global_metrics['val_f1'].append(val_f1)
        
        print(f"  Round Metrics:")
        print(f"    Average Client Loss: {global_metrics['train_loss'][-1]:.4f}")
        print(f"    Validation Accuracy: {val_acc:.2%}")
        print(f"    Validation F1-Score: {val_f1:.4f}")
    
    # Phase 6: Results and Visualization
    print("\nPhase 6: Generating results and visualizations...")
    
    # Create results dataframe
    results_df = pd.DataFrame(global_metrics)
    print("\nTraining Summary:")
    print(results_df.to_string(index=False))
    
    # Plot training curves
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].plot(results_df['round'], results_df['train_loss'], 'b-o', linewidth=2)
    axes[0, 0].set_title('Training Loss Progression')
    axes[0, 0].set_xlabel('Global Round')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(results_df['round'], results_df['val_accuracy'], 'g-s', linewidth=2)
    axes[0, 1].set_title('Validation Accuracy')
    axes[0, 1].set_xlabel('Global Round')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(results_df['round'], results_df['val_precision'], 'r-^', label='Precision', linewidth=2)
    axes[1, 0].plot(results_df['round'], results_df['val_recall'], 'm-*', label='Recall', linewidth=2)
    axes[1, 0].set_title('Precision and Recall')
    axes[1, 0].set_xlabel('Global Round')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(results_df['round'], results_df['val_f1'], 'c-D', linewidth=2)
    axes[1, 1].set_title('F1-Score Progression')
    axes[1, 1].set_xlabel('Global Round')
    axes[1, 1].set_ylabel('F1-Score')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('federated_training_metrics.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Generate classification report
    print("\nFinal Classification Report:")
    final_report = classification_report(
        all_labels, all_preds,
        target_names=train_dataset.classes,
        digits=4
    )
    print(final_report)
    
    # Save the trained model
    model_save_path = 'federated_image_classifier.pth'
    torch.save({
        'model_state_dict': trainer.global_model.state_dict(),
        'class_to_idx': train_dataset.class_to_idx,
        'classes': train_dataset.classes,
        'config': CONFIG
    }, model_save_path)
    
    print(f"\nModel saved to: {model_save_path}")
    print("\n" + "=" * 60)
    print("FEDERATED TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    main()