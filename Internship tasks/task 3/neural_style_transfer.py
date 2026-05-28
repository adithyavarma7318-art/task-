#!/usr/bin/env python3
"""
CODETECH SOLUTION - SEMESTER VACATION INTERNSHIP
Neural Style Transfer Tool
Author: [Your Name]
Description: Applies artistic styles to photos using a pre-trained CNN.
"""

import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    import torchvision.models as models
    import torchvision.transforms as transforms
except ImportError as exc:
    raise ImportError(
        "PyTorch and torchvision are required to run this script. "
        "Install them with `pip install torch torchvision` in your Python environment."
    ) from exc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class ContentLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target.detach()
        self.loss = 0.0

    def forward(self, input):
        self.loss = F.mse_loss(input, self.target)
        return input

class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super().__init__()
        self.target = self.gram_matrix(target_feature).detach()
        self.loss = 0.0

    @staticmethod
    def gram_matrix(input_tensor):
        b, c, h, w = input_tensor.size()
        features = input_tensor.view(b * c, h * w)
        G = torch.mm(features, features.t())
        return G.div(b * c * h * w)

    def forward(self, input):
        G = self.gram_matrix(input)
        self.loss = F.mse_loss(G, self.target)
        return input

class Normalization(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.mean = torch.tensor(mean).view(-1, 1, 1).to(DEVICE)
        self.std = torch.tensor(std).view(-1, 1, 1).to(DEVICE)

    def forward(self, img):
        return (img - self.mean) / self.std

class NeuralStyleTransfer:
    """Extracts content from one image and style from another using a pre-trained CNN."""

    def __init__(self, content_weight=1e5, style_weight=1e10, tv_weight=1e-6):
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.tv_weight = tv_weight
        self.content_layers = ['conv_4']
        self.style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']
        self.cnn = models.vgg19(pretrained=True).features.to(DEVICE).eval()
        self.normalization_mean = [0.485, 0.456, 0.406]
        self.normalization_std = [0.229, 0.224, 0.225]

    def load_image(self, path, max_dim=512, target_shape=None):
        image = Image.open(path).convert('RGB')
        if target_shape is None:
            size = max(image.size)
            if size > max_dim:
                scale = max_dim / size
                image = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
        else:
            target_height, target_width = target_shape
            image = image.resize((target_width, target_height), Image.LANCZOS)

        loader = transforms.Compose([
            transforms.ToTensor(),
        ])
        image = loader(image).unsqueeze(0).to(DEVICE)
        return image

    def tensor_to_image(self, tensor):
        tensor = tensor.detach().cpu().squeeze(0)
        tensor = torch.clamp(tensor, 0.0, 1.0)
        return transforms.ToPILImage()(tensor)

    def get_style_model_and_losses(self, style_img, content_img):
        normalization = Normalization(self.normalization_mean, self.normalization_std)
        model = nn.Sequential(normalization)
        style_losses = []
        content_losses = []

        conv_counter = 0
        for layer in self.cnn.children():
            if isinstance(layer, nn.Conv2d):
                conv_counter += 1
                name = f'conv_{conv_counter}'
            elif isinstance(layer, nn.ReLU):
                name = f'relu_{conv_counter}'
                layer = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                name = f'pool_{conv_counter}'
            elif isinstance(layer, nn.BatchNorm2d):
                name = f'bn_{conv_counter}'
            else:
                name = f'layer_{conv_counter}'

            model.add_module(name, layer)

            if name in self.content_layers:
                target = model(content_img).detach()
                content_loss = ContentLoss(target)
                model.add_module(f'content_loss_{conv_counter}', content_loss)
                content_losses.append(content_loss)

            if name in self.style_layers:
                target_feature = model(style_img).detach()
                style_loss = StyleLoss(target_feature)
                model.add_module(f'style_loss_{conv_counter}', style_loss)
                style_losses.append(style_loss)

        for i in range(len(model) - 1, -1, -1):
            if isinstance(model[i], ContentLoss) or isinstance(model[i], StyleLoss):
                model = model[:i + 1]
                break

        return model, style_losses, content_losses

    @staticmethod
    def total_variation_loss(img):
        return torch.sum(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])) + torch.sum(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]))

    def transfer(self, content_path, style_path, output_path, epochs=300, step=50):
        # Resolve paths relative to script directory
        if not os.path.isabs(content_path):
            content_path = os.path.join(BASE_DIR, content_path)
        if not os.path.isabs(style_path):
            style_path = os.path.join(BASE_DIR, style_path)
        if not os.path.isabs(output_path):
            output_path = os.path.join(BASE_DIR, output_path)

        content_image = self.load_image(content_path)
        _, _, content_height, content_width = content_image.shape
        style_image = self.load_image(style_path, target_shape=(content_height, content_width))

        model, style_losses, content_losses = self.get_style_model_and_losses(style_image, content_image)

        generated = content_image.clone().requires_grad_(True)
        optimizer = optim.Adam([generated], lr=0.02)

        print("🎨 Starting Neural Style Transfer...")
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad()
            model(generated)

            style_score = sum(loss.loss for loss in style_losses)
            content_score = sum(loss.loss for loss in content_losses)
            tv_score = self.total_variation_loss(generated)
            loss = (
                self.style_weight * style_score +
                self.content_weight * content_score +
                self.tv_weight * tv_score
            )

            loss.backward()
            optimizer.step()
            generated.data.clamp_(0.0, 1.0)

            if epoch % step == 0 or epoch == epochs:
                print(
                    f"Step {epoch:4d} | Total: {loss.item():.2f} | "
                    f"Style: {style_score.item():.2f} | Content: {content_score.item():.2f} | TV: {tv_score.item():.2f}"
                )

        styled_img = self.tensor_to_image(generated)
        styled_img.save(output_path)

        print(f"\n✅ Saving styled image to: {output_path}")
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 3, 1)
        plt.imshow(Image.open(content_path))
        plt.title("Content")
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(Image.open(style_path))
        plt.title("Style")
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(styled_img)
        plt.title("Styled Output")
        plt.axis('off')

        plt.tight_layout()
        plt.show()

        return styled_img


def download_sample_images():
    """Automatically downloads sample images if missing."""
    urls = {
        "content.jpg": "https://pytorch.org/tutorials/_static/img/neural-style/dancing.jpg",
        "style.jpg": "https://pytorch.org/tutorials/_static/img/neural-style/picasso.jpg"
    }
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    for name, url in urls.items():
        target_path = os.path.join(BASE_DIR, name)
        if not os.path.exists(target_path):
            print(f"⬇️  Downloading {name} to {target_path}...")
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req) as response, open(target_path, 'wb') as out_file:
                    out_file.write(response.read())
            except Exception as exc:
                raise RuntimeError(
                    f"Unable to download {name}. Please place a compatible image at '{target_path}' and rerun the script. "
                    f"Error: {exc}"
                )


if __name__ == "__main__":
    print("=" * 60)
    print("       CODETECH SOLUTION: NEURAL STYLE TRANSFER")
    print("=" * 60)

    download_sample_images()

    nst = NeuralStyleTransfer(content_weight=1e5, style_weight=1e10, tv_weight=1e-6)
    nst.transfer("content.jpg", "style.jpg", "output_styled.jpg", epochs=300, step=50)
    print("🎉 Process complete! Check 'output_styled.jpg' in your working directory.")
