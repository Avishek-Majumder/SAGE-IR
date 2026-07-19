import os
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw
import argparse

def generate_synthetic_image(size=(256, 256)):
    """Generates a simple geometric image."""
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 150, 150], fill="red")
    draw.ellipse([100, 100, 200, 200], fill="blue")
    return img

def apply_noise(img_tensor):
    """Applies gaussian noise."""
    noise = torch.randn_like(img_tensor) * 0.1
    return torch.clamp(img_tensor + noise, 0, 1)

def main(output_dir, num_samples):
    os.makedirs(os.path.join(output_dir, 'clean'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'degraded'), exist_ok=True)

    to_tensor = T.ToTensor()
    to_pil = T.ToPILImage()

    for i in range(num_samples):
        clean_img = generate_synthetic_image()
        clean_tensor = to_tensor(clean_img)
        
        # apply synthetic noise as a proxy for degradation
        degraded_tensor = apply_noise(clean_tensor)
        degraded_img = to_pil(degraded_tensor)
        
        clean_img.save(os.path.join(output_dir, 'clean', f'img_{i:04d}.png'))
        degraded_img.save(os.path.join(output_dir, 'degraded', f'img_{i:04d}.png'))
        
    print(f"Generated {num_samples} smoke test samples in {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='local_samples/smoke_dataset')
    parser.add_argument('--num_samples', type=int, default=10)
    args = parser.parse_args()
    main(args.output_dir, args.num_samples)
