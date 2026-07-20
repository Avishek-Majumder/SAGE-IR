import os
import json
import hashlib
import random
import torch
import numpy as np

# Official DIV2K has 800 training images (0001 to 0800)
# We will deterministically select 64 for train, and 16 for val.
# Seeded explicitly to avoid changes.

def generate_div2k_manifests(output_dir="docs/manifests", seed=42):
    os.makedirs(output_dir, exist_ok=True)
    train_manifest_path = os.path.join(output_dir, "div2k_pilot_train.json")
    val_manifest_path = os.path.join(output_dir, "div2k_pilot_val.json")
    
    if os.path.exists(train_manifest_path) and os.path.exists(val_manifest_path):
        print("Manifests already exist. Loading...")
        with open(train_manifest_path, "r") as f:
            train_ids = json.load(f)
        with open(val_manifest_path, "r") as f:
            val_ids = json.load(f)
        
        train_hash = hashlib.sha256(json.dumps(train_ids).encode()).hexdigest()
        val_hash = hashlib.sha256(json.dumps(val_ids).encode()).hexdigest()
        print(f"Train Hash: {train_hash[:8]} | Val Hash: {val_hash[:8]}")
        return train_ids, val_ids

    # Generate deterministically
    random.seed(seed)
    all_ids = [f"{i:04d}" for i in range(1, 801)]
    random.shuffle(all_ids)
    
    train_ids = sorted(all_ids[:64])
    val_ids = sorted(all_ids[64:80])
    
    with open(train_manifest_path, "w") as f:
        json.dump(train_ids, f, indent=2)
    with open(val_manifest_path, "w") as f:
        json.dump(val_ids, f, indent=2)
        
    train_hash = hashlib.sha256(json.dumps(train_ids).encode()).hexdigest()
    val_hash = hashlib.sha256(json.dumps(val_ids).encode()).hexdigest()
    
    print(f"Generated Manifests. Train Hash: {train_hash[:8]} | Val Hash: {val_hash[:8]}")
    return train_ids, val_ids

# --- Degradation Functions ---

def apply_noise(img, severity=0.1, poisson=False):
    if poisson:
        # Simple Poisson approximation
        vals = len(np.unique(img))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(img * vals) / float(vals)
        return torch.tensor(noisy).float()
    else:
        noise = torch.randn_like(img) * severity
        return torch.clamp(img + noise, 0, 1)

def apply_blur(img, severity=1.0, type='gaussian'):
    # In practice, use torchvision.transforms.functional.gaussian_blur
    # or a motion blur kernel. For now, simulate with a basic local mean if needed,
    # or use PyTorch 2D conv.
    import torchvision.transforms.functional as TF
    if type == 'gaussian':
        kernel_size = max(3, int(severity * 5) // 2 * 2 + 1)
        return TF.gaussian_blur(img, kernel_size=[kernel_size, kernel_size])
    return img # fallback

def apply_lowlight(img, gamma=0.3, noise_severity=0.05):
    img = torch.pow(img, 1.0/gamma)
    return apply_noise(img, severity=noise_severity)

def apply_jpeg(img, quality=50):
    # PyTorch natively supports JPEG encode/decode for testing
    import torchvision.transforms.functional as TF
    import torchvision.io as io
    img_u8 = (img * 255).byte()
    # Save to memory buffer and decode
    buffer = io.encode_jpeg(img_u8, quality=quality)
    decoded = io.decode_jpeg(buffer)
    return decoded.float() / 255.0

def apply_mixed(img):
    # Two-component mixed degradation
    img = apply_blur(img, severity=0.5)
    img = apply_noise(img, severity=0.05)
    return img

class DIV2KPilotDataset(torch.utils.data.Dataset):
    def __init__(self, image_ids, data_dir=None, crop_size=128, split='train'):
        self.image_ids = image_ids
        self.crop_size = crop_size
        self.split = split
        self.data_dir = data_dir
        
    def __len__(self):
        # Sample multiple crops per image during training
        return len(self.image_ids) * (4 if self.split == 'train' else 1)
        
    def __getitem__(self, idx):
        img_id = self.image_ids[idx % len(self.image_ids)]
        
        if self.data_dir and os.path.exists(self.data_dir):
            import torchvision.io as io
            import torchvision.transforms.functional as TF
            # Official DIV2K HR images are .png
            img_path = os.path.join(self.data_dir, f"{img_id}.png")
            img = io.read_image(img_path).float() / 255.0
            
            # Random Crop
            _, h, w = img.shape
            if h > self.crop_size and w > self.crop_size:
                top = random.randint(0, h - self.crop_size)
                left = random.randint(0, w - self.crop_size)
                clean_crop = TF.crop(img, top, left, self.crop_size, self.crop_size)
            else:
                clean_crop = TF.resize(img, [self.crop_size, self.crop_size])
        else:
            # Fallback to random tensor if data_dir is invalid or missing (for local testing only)
            clean_crop = torch.rand(3, self.crop_size, self.crop_size)
        
        # Select degradation
        degradations = ['noise', 'blur', 'lowlight', 'jpeg', 'mixed']
        deg_type = random.choice(degradations)
        
        if deg_type == 'noise':
            deg_crop = apply_noise(clean_crop)
        elif deg_type == 'blur':
            deg_crop = apply_blur(clean_crop)
        elif deg_type == 'lowlight':
            deg_crop = apply_lowlight(clean_crop)
        elif deg_type == 'jpeg':
            deg_crop = apply_jpeg(clean_crop)
        else:
            deg_crop = apply_mixed(clean_crop)
            
        return deg_crop, clean_crop, img_id, deg_type

if __name__ == "__main__":
    train_ids, val_ids = generate_div2k_manifests()
