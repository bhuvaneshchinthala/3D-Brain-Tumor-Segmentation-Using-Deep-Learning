import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Paths to dataset
TRAINING_PATH = 'BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData'
VALIDATION_PATH = 'BraTS2020_ValidationData'

# BraTS Dataset class
class BraTSDataset(Dataset):
    def __init__(self, data_dir, subject_ids, transform=None):
        self.data_dir = data_dir
        self.subject_ids = subject_ids
        self.transform = transform
        
    def __len__(self):
        return len(self.subject_ids)
    
    def __getitem__(self, idx):
        subject_id = self.subject_ids[idx]
        
        # Load all modalities and segmentation mask
        flair_path = os.path.join(self.data_dir, subject_id, f"{subject_id}_flair.nii")
        t1_path = os.path.join(self.data_dir, subject_id, f"{subject_id}_t1.nii")
        t1ce_path = os.path.join(self.data_dir, subject_id, f"{subject_id}_t1ce.nii")
        t2_path = os.path.join(self.data_dir, subject_id, f"{subject_id}_t2.nii")
        seg_path = os.path.join(self.data_dir, subject_id, f"{subject_id}_seg.nii")
        
        # Load images
        flair = self.load_nifti(flair_path)
        t1 = self.load_nifti(t1_path)
        t1ce = self.load_nifti(t1ce_path)
        t2 = self.load_nifti(t2_path)
        seg = self.load_nifti(seg_path)
        
        # Combine all modalities as channels
        image = np.stack([flair, t1, t1ce, t2], axis=0)
        
        # Convert to torch tensors
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(seg).long()
        
        # Normalize each modality
        for c in range(image.shape[0]):
            image[c] = self.normalize(image[c])
        
        # Apply transforms if any
        if self.transform:
            image = self.transform(image)
        
        return {'image': image, 'mask': mask}
        
    def load_nifti(self, file_path):
        nifti_img = nib.load(file_path)
        return nifti_img.get_fdata()
    
    def normalize(self, data):
        # Normalize to zero mean and unit variance
        data_mean = data.mean()
        data_std = data.std()
        return (data - data_mean) / (data_std + 1e-10)

# 3D UNet model
class UNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=4, init_features=32):
        super(UNet3D, self).__init__()
        
        features = init_features
        self.encoder1 = self._block(in_channels, features, name="enc1")
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.encoder2 = self._block(features, features * 2, name="enc2")
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.encoder3 = self._block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.bottleneck = self._block(features * 4, features * 8, name="bottleneck")
        
        self.upconv3 = nn.ConvTranspose3d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = self._block((features * 4) * 2, features * 4, name="dec3")
        
        self.upconv2 = nn.ConvTranspose3d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = self._block((features * 2) * 2, features * 2, name="dec2")
        
        self.upconv1 = nn.ConvTranspose3d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = self._block(features * 2, features, name="dec1")
        
        self.conv = nn.Conv3d(in_channels=features, out_channels=out_channels, kernel_size=1)
    
    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        
        bottleneck = self.bottleneck(self.pool3(enc3))
        
        dec3 = self.upconv3(bottleneck)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        
        return self.conv(dec1)
    
    def _block(self, in_channels, features, name):
        return nn.Sequential(
            nn.Conv3d(in_channels, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(features),
            nn.ReLU(inplace=True),
            nn.Conv3d(features, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(features),
            nn.ReLU(inplace=True)
        )

# Function to calculate Dice coefficient
def dice_coefficient(y_pred, y_true, smooth=1e-6):
    y_pred = torch.sigmoid(y_pred)
    y_pred = (y_pred > 0.5).float()
    
    intersection = (y_pred * y_true).sum(dim=(2, 3, 4))
    union = y_pred.sum(dim=(2, 3, 4)) + y_true.sum(dim=(2, 3, 4))
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean()

# Patch extraction for memory efficiency
def extract_patches(image, patch_size=64, overlap=16):
    patches = []
    coords = []
    
    D, H, W = image.shape[1:]
    stride = patch_size - overlap
    
    for d in range(0, D - patch_size + 1, stride):
        for h in range(0, H - patch_size + 1, stride):
            for w in range(0, W - patch_size + 1, stride):
                patch = image[:, d:d+patch_size, h:h+patch_size, w:w+patch_size]
                patches.append(patch)
                coords.append((d, h, w))
    
    return patches, coords

# Stitch patches back to the original volume
def stitch_patches(patches, coords, original_shape, patch_size=64):
    C, D, H, W = original_shape
    volume = np.zeros(original_shape)
    weight_map = np.zeros((D, H, W))
    
    for patch, (d, h, w) in zip(patches, coords):
        volume[:, d:d+patch_size, h:h+patch_size, w:w+patch_size] += patch
        weight_map[d:d+patch_size, h:h+patch_size, w:w+patch_size] += 1
    
    # Average overlapping patches
    weight_map = np.maximum(weight_map, 1)
    for c in range(C):
        volume[c] /= weight_map
    
    return volume

# Training function
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=50):
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_dice = 0.0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Training"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Calculate Dice score (for whole tumor)
            bin_mask = (masks > 0).float()
            train_dice += dice_coefficient(outputs[:, 1:], bin_mask).item()
        
        train_loss /= len(train_loader)
        train_dice /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Validation"):
                images = batch['image'].to(device)
                masks = batch['mask'].to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                
                val_loss += loss.item()
                
                # Calculate Dice score (for whole tumor)
                bin_mask = (masks > 0).float()
                val_dice += dice_coefficient(outputs[:, 1:], bin_mask).item()
        
        val_loss /= len(val_loader)
        val_dice /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}")
        
        # Save the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_brain_tumor_model.pth')
            print(f"Model saved at epoch {epoch+1}")

# Main execution function
def main():
    # Get all subject IDs
    subject_dirs = [d for d in os.listdir(TRAINING_PATH) if os.path.isdir(os.path.join(TRAINING_PATH, d))]
    
    # Split into train and validation
    train_ids, val_ids = train_test_split(subject_dirs, test_size=0.2, random_state=42)
    
    # Create datasets
    train_dataset = BraTSDataset(TRAINING_PATH, train_ids)
    val_dataset = BraTSDataset(TRAINING_PATH, val_ids)
    
    # Create patch-based data loaders
    patch_size = 64
    batch_size = 4
    
    def patch_collate_fn(batch):
        images = []
        masks = []
        
        for item in batch:
            img = item['image']
            msk = item['mask']
            
            # Extract patches
            img_patches, coords = extract_patches(img.unsqueeze(0), patch_size)
            msk_patches = []
            
            for d, h, w in coords:
                msk_patch = msk[d:d+patch_size, h:h+patch_size, w:w+patch_size]
                msk_patches.append(msk_patch)
            
            images.extend(img_patches)
            masks.extend(msk_patches)
        
        images = torch.stack(images)
        masks = torch.stack(masks)
        
        return {'image': images, 'mask': masks}
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=patch_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=patch_collate_fn)
    
    # Create the model
    model = UNet3D(in_channels=4, out_channels=4).to(device)  # 4 input channels (FLAIR, T1, T1CE, T2), 4 output classes
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    
    # Train the model
    train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=30)
    
    # Visualize results
    visualize_results(model, val_dataset)

# Function to visualize segmentation results
def visualize_results(model, dataset, num_samples=3):
    model.eval()
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    for i in range(num_samples):
        # Get a random sample
        idx = np.random.randint(0, len(dataset))
        sample = dataset[idx]
        
        image = sample['image'].unsqueeze(0).to(device)
        true_mask = sample['mask'].cpu().numpy()
        
        # Perform inference
        with torch.no_grad():
            # Extract patches for memory efficiency
            patches, coords = extract_patches(image, patch_size=64)
            pred_patches = []
            
            for patch in patches:
                pred = model(patch.to(device))
                pred_patches.append(pred.cpu())
            
            # Stitch back the patches
            prediction = stitch_patches(pred_patches, coords, image.shape)
            prediction = F.softmax(torch.from_numpy(prediction), dim=1).numpy()
            
            # Get the predicted segmentation mask
            pred_mask = np.argmax(prediction, axis=1)[0]
        
        # Select a middle slice for visualization
        slice_idx = true_mask.shape[0] // 2
        
        # Plot FLAIR image
        axes[i, 0].imshow(image[0, 0, slice_idx].cpu().numpy(), cmap='gray')
        axes[i, 0].set_title('FLAIR Image')
        axes[i, 0].axis('off')
        
        # Plot true segmentation
        axes[i, 1].imshow(true_mask[slice_idx], cmap='viridis')
        axes[i, 1].set_title('True Segmentation')
        axes[i, 1].axis('off')
        
        # Plot predicted segmentation
        axes[i, 2].imshow(pred_mask[slice_idx], cmap='viridis')
        axes[i, 2].set_title('Predicted Segmentation')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('segmentation_results.png')
    plt.show()

if __name__ == "__main__":
    main() 