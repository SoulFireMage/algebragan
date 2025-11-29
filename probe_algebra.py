"""
Probe the Learned Algebra: What does i ∘ j look like?
=====================================================
Loads a trained AlgebraGAN and systematically explores what the
learned operation does to digit pairs.

Questions we're asking:
- Is there structure? Does 3∘4 look different from 4∘3?
- Any identity-ish behaviour? Does 0∘x ≈ x or 1∘x ≈ x?
- Idempotence? Does 3∘3 ≈ 3?
- Does it accidentally learn addition mod 10?

Usage:
    python probe_algebra.py                          # Uses outputs/algebra_gan.pt
    python probe_algebra.py --model path/to/model.pt # Custom model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse


class OperationNet(nn.Module):
    """Same as in algebra_gan.py - need to match architecture"""
    def __init__(self, dim=784, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
            nn.Sigmoid()
        )
    
    def forward(self, x, y):
        return self.net(torch.cat([x, y], dim=-1))


class Discriminator(nn.Module):
    """Same as in algebra_gan.py"""
    def __init__(self, dim=784, hidden=256):
        super().__init__()
        self.layer1 = nn.utils.spectral_norm(nn.Linear(dim, hidden))
        self.layer2 = nn.utils.spectral_norm(nn.Linear(hidden, hidden))
        self.layer3 = nn.Linear(hidden, 1)
        self.act = nn.LeakyReLU(0.2)
    
    def forward(self, x):
        x = self.act(self.layer1(x))
        x = self.act(self.layer2(x))
        return self.layer3(x)
    
    def get_features(self, x):
        x = self.act(self.layer1(x))
        x = self.act(self.layer2(x))
        return x


class AlgebraGAN(nn.Module):
    """Same as in algebra_gan.py"""
    def __init__(self, dim=784):
        super().__init__()
        self.op = OperationNet(dim)
        self.disc = Discriminator(dim)
        self.dim = dim
    
    def compose(self, x, y):
        return self.op(x, y)


def get_digit_examples(loader, device, num_per_digit=5):
    """Collect example images for each digit 0-9"""
    digits = {i: [] for i in range(10)}
    
    for data, labels in loader:
        data = data.view(-1, 784)
        for img, label in zip(data, labels):
            l = label.item()
            if len(digits[l]) < num_per_digit:
                digits[l].append(img.to(device))
        
        # Check if we have enough
        if all(len(v) >= num_per_digit for v in digits.values()):
            break
    
    # Stack into tensors
    return {k: torch.stack(v) for k, v in digits.items()}


def make_composition_grid(model, digits, device):
    """Create 10x10 grid showing i ∘ j for all digit pairs"""
    model.eval()
    grid = np.zeros((10, 10, 28, 28))
    
    with torch.no_grad():
        for i in range(10):
            for j in range(10):
                # Use first example of each digit
                a = digits[i][0:1]
                b = digits[j][0:1]
                result = model.compose(a, b)
                grid[i, j] = result.cpu().view(28, 28).numpy()
    
    return grid


def make_commutativity_grid(model, digits, device):
    """Show |a∘b - b∘a| for all pairs - how non-commutative is it?"""
    model.eval()
    grid = np.zeros((10, 10, 28, 28))
    
    with torch.no_grad():
        for i in range(10):
            for j in range(10):
                a = digits[i][0:1]
                b = digits[j][0:1]
                ab = model.compose(a, b)
                ba = model.compose(b, a)
                diff = (ab - ba).abs()
                grid[i, j] = diff.cpu().view(28, 28).numpy()
    
    return grid


def check_identity_candidates(model, digits, device):
    """Check if any digit acts like an identity: d∘x ≈ x"""
    model.eval()
    identity_scores = {}
    
    with torch.no_grad():
        for candidate in range(10):
            total_diff = 0
            count = 0
            for other in range(10):
                for example in digits[other]:
                    x = example.unsqueeze(0)
                    d = digits[candidate][0:1]
                    
                    # Check d∘x ≈ x (left identity)
                    dx = model.compose(d, x)
                    left_diff = F.mse_loss(dx, x).item()
                    
                    # Check x∘d ≈ x (right identity)  
                    xd = model.compose(x, d)
                    right_diff = F.mse_loss(xd, x).item()
                    
                    total_diff += (left_diff + right_diff) / 2
                    count += 1
            
            identity_scores[candidate] = total_diff / count
    
    return identity_scores


def check_idempotence(model, digits, device):
    """Check if a∘a ≈ a for each digit"""
    model.eval()
    idempotence_scores = {}
    
    with torch.no_grad():
        for d in range(10):
            total_diff = 0
            for example in digits[d]:
                a = example.unsqueeze(0)
                aa = model.compose(a, a)
                diff = F.mse_loss(aa, a).item()
                total_diff += diff
            idempotence_scores[d] = total_diff / len(digits[d])
    
    return idempotence_scores


def check_addition_mod10(model, digits, device):
    """Does i∘j look more like (i+j) mod 10 than random?"""
    model.eval()
    
    # We'll measure: is the result of i∘j closer to digit (i+j)%10 
    # than to a random digit?
    correct_closer = 0
    total = 0
    
    with torch.no_grad():
        for i in range(10):
            for j in range(10):
                a = digits[i][0:1]
                b = digits[j][0:1]
                result = model.compose(a, b)
                
                expected_digit = (i + j) % 10
                expected_examples = digits[expected_digit]
                
                # Distance to expected digit
                dist_to_expected = min(
                    F.mse_loss(result, ex.unsqueeze(0)).item() 
                    for ex in expected_examples
                )
                
                # Distance to random other digit
                random_digit = (expected_digit + 5) % 10  # Pick something different
                random_examples = digits[random_digit]
                dist_to_random = min(
                    F.mse_loss(result, ex.unsqueeze(0)).item()
                    for ex in random_examples
                )
                
                if dist_to_expected < dist_to_random:
                    correct_closer += 1
                total += 1
    
    return correct_closer / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='outputs/algebra_gan.pt')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model}")
    model = AlgebraGAN(dim=784).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    
    # Load MNIST
    transform = transforms.ToTensor()
    test_data = datasets.MNIST('./data', train=False, download=True, transform=transform)
    loader = DataLoader(test_data, batch_size=100, shuffle=True)
    
    # Get example digits
    print("Collecting digit examples...")
    digits = get_digit_examples(loader, device, num_per_digit=5)
    
    # === Analysis ===
    
    print("\n" + "="*60)
    print("PROBING THE LEARNED ALGEBRA")
    print("="*60)
    
    # 1. Identity candidates
    print("\n--- Identity Check: which digit acts most like an identity? ---")
    identity_scores = check_identity_candidates(model, digits, device)
    sorted_identity = sorted(identity_scores.items(), key=lambda x: x[1])
    print("Digit | Avg distance from x when composed (lower = more identity-like)")
    for digit, score in sorted_identity:
        bar = "█" * int(50 * (1 - score / max(identity_scores.values())))
        print(f"  {digit}   | {score:.4f} {bar}")
    best_identity = sorted_identity[0][0]
    print(f"\nBest identity candidate: {best_identity}")
    
    # 2. Idempotence
    print("\n--- Idempotence Check: is a∘a ≈ a? ---")
    idempotence_scores = check_idempotence(model, digits, device)
    sorted_idemp = sorted(idempotence_scores.items(), key=lambda x: x[1])
    print("Digit | Avg distance of a∘a from a (lower = more idempotent)")
    for digit, score in sorted_idemp:
        bar = "█" * int(50 * (1 - score / max(idempotence_scores.values())))
        print(f"  {digit}   | {score:.4f} {bar}")
    most_idempotent = sorted_idemp[0][0]
    print(f"\nMost idempotent digit: {most_idempotent}")
    
    # 3. Addition mod 10?
    print("\n--- Addition mod 10 Check ---")
    add_score = check_addition_mod10(model, digits, device)
    print(f"Fraction where i∘j is closer to (i+j)%10 than random: {add_score:.1%}")
    if add_score > 0.6:
        print("→ Some evidence the operation learned addition-like structure!")
    elif add_score > 0.4:
        print("→ Weak/no evidence for addition structure")
    else:
        print("→ Operation is doing something else entirely")
    
    # === Visualisations ===
    
    Path('outputs').mkdir(exist_ok=True)
    
    # 4. Full composition grid
    print("\n--- Generating 10×10 composition grid ---")
    comp_grid = make_composition_grid(model, digits, device)
    
    fig, axes = plt.subplots(10, 10, figsize=(15, 15))
    for i in range(10):
        for j in range(10):
            axes[i, j].imshow(comp_grid[i, j], cmap='gray')
            axes[i, j].axis('off')
            if i == 0:
                axes[i, j].set_title(f'{j}', fontsize=10)
            if j == 0:
                axes[i, j].set_ylabel(f'{i}', fontsize=10, rotation=0, labelpad=15)
    
    fig.suptitle('Learned Operation: row ∘ column', fontsize=14)
    plt.tight_layout()
    plt.savefig('outputs/composition_grid.png', dpi=150)
    print("Saved: outputs/composition_grid.png")
    
    # 5. Commutativity heatmap
    print("\n--- Generating commutativity analysis ---")
    comm_grid = make_commutativity_grid(model, digits, device)
    
    # Summarise as scalar per cell
    comm_summary = np.mean(comm_grid, axis=(2, 3))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(comm_summary, cmap='hot')
    ax.set_xlabel('j')
    ax.set_ylabel('i')
    ax.set_title('Non-commutativity: mean |i∘j - j∘i|')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    plt.colorbar(im, label='Mean absolute difference')
    plt.tight_layout()
    plt.savefig('outputs/commutativity_heatmap.png', dpi=150)
    print("Saved: outputs/commutativity_heatmap.png")
    
    # 6. Show some interesting compositions
    print("\n--- Sample compositions ---")
    fig, axes = plt.subplots(3, 6, figsize=(15, 8))
    
    interesting_pairs = [
        (3, 4), (4, 3),  # Your original
        (1, 1), (0, 0),  # Idempotence test
        (1, 5), (5, 1),  # Commutativity test
        (2, 3), (3, 2),  # More commutativity
        (7, 8), (8, 7),  # High digits
    ]
    
    with torch.no_grad():
        for idx, (i, j) in enumerate(interesting_pairs[:6]):
            row = idx // 6
            col = (idx % 6)
            
            a = digits[i][0:1]
            b = digits[j][0:1]
            result = model.compose(a, b)
            
            # Show a, b, result in columns
            axes[0, idx].imshow(a.cpu().view(28, 28), cmap='gray')
            axes[0, idx].set_title(f'a={i}')
            axes[0, idx].axis('off')
            
            axes[1, idx].imshow(b.cpu().view(28, 28), cmap='gray')
            axes[1, idx].set_title(f'b={j}')
            axes[1, idx].axis('off')
            
            axes[2, idx].imshow(result.cpu().view(28, 28), cmap='gray')
            axes[2, idx].set_title(f'{i}∘{j}')
            axes[2, idx].axis('off')
    
    fig.suptitle('Sample Compositions', fontsize=14)
    plt.tight_layout()
    plt.savefig('outputs/sample_compositions.png', dpi=150)
    print("Saved: outputs/sample_compositions.png")
    
    print("\n" + "="*60)
    print("Done! Check the outputs/ folder for visualisations.")
    print("="*60)


if __name__ == '__main__':
    main()
