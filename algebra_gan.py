"""
Algebra-GAN: Learning Algebraic Structures as First-Class Objects
=================================================================
Spawned from a conversation where Richard "just said things" to Kimi while on his phone.
Implements her spec: learn a binary operation that satisfies algebraic laws (associativity etc).

Usage:
    python algebra_gan.py                    # Train on MNIST
    python algebra_gan.py --epochs 50        # More training
    python algebra_gan.py --law commutative  # Learn commutativity instead
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import argparse
from pathlib import Path


class OperationNet(nn.Module):
    """Learns a binary operation: (x, y) -> z where x, y, z ∈ ℝ^d"""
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
            nn.Sigmoid()  # Keep outputs in [0,1] like images
        )
    
    def forward(self, x, y):
        return self.net(torch.cat([x, y], dim=-1))


class Discriminator(nn.Module):
    """Tells real samples from operation outputs - keeps us in-distribution
    
    Now with spectral norm to prevent collapse (Kimi's fix #1)
    Also exposes penultimate layer for kernel-trick law enforcement (fix #2)
    """
    def __init__(self, dim=784, hidden=256):
        super().__init__()
        # Spectral norm prevents discriminator from winning too hard
        self.layer1 = nn.utils.spectral_norm(nn.Linear(dim, hidden))
        self.layer2 = nn.utils.spectral_norm(nn.Linear(hidden, hidden))
        self.layer3 = nn.Linear(hidden, 1)  # No spectral norm on final layer
        self.act = nn.LeakyReLU(0.2)
    
    def forward(self, x):
        x = self.act(self.layer1(x))
        x = self.act(self.layer2(x))
        return self.layer3(x)
    
    def get_features(self, x):
        """Return penultimate layer features for kernel-trick law loss"""
        x = self.act(self.layer1(x))
        x = self.act(self.layer2(x))
        return x  # Don't pass through final layer


class AlgebraGAN(nn.Module):
    """The full system: learns an algebra over your data"""
    def __init__(self, dim=784):
        super().__init__()
        self.op = OperationNet(dim)
        self.disc = Discriminator(dim)
        self.dim = dim
    
    def compose(self, x, y):
        """The learned binary operation: x ∘ y"""
        return self.op(x, y)
    
    def algebraic_laws(self, a, b, c, law='associative', use_kernel=True):
        """Measure violation of algebraic law - this is the magic
        
        Args:
            use_kernel: If True, enforce law in latent space (Kimi's fix #2)
                       This prevents grey-mush solutions where law holds
                       trivially in pixel space but has no semantics.
        """
        if law == 'associative':
            # (a ∘ b) ∘ c  vs  a ∘ (b ∘ c)
            left = self.compose(self.compose(a, b), c)
            right = self.compose(a, self.compose(b, c))
        elif law == 'commutative':
            # a ∘ b  vs  b ∘ a
            left = self.compose(a, b)
            right = self.compose(b, a)
        elif law == 'anticommutative':
            # a ∘ b  vs  -(b ∘ a)  (well, 1 - (b ∘ a) for [0,1] range)
            left = self.compose(a, b)
            right = 1.0 - self.compose(b, a)
        else:
            raise ValueError(f"Unknown law: {law}")
        
        if use_kernel:
            # Kernel trick: enforce law in discriminator's latent space
            # This means "same meaning" not just "same pixels"
            left_features = self.disc.get_features(left)
            right_features = self.disc.get_features(right)
            law_loss = F.mse_loss(left_features, right_features)
        else:
            # Raw pixel space (can lead to grey mush)
            law_loss = F.mse_loss(left, right)
        
        return law_loss, left, right
    
    def minimal_change_penalty(self, a, b, result):
        """Kimi's fix #1b: prevent collapse to constant by encouraging
        the operation to stay 'near' its inputs in some sense.
        
        This is the "first germ of a conservation law" - the thing that
        stops degenerate solutions is itself an algebraic constraint.
        """
        # Result should be closer to inputs than to random noise
        dist_to_a = F.mse_loss(result, a)
        dist_to_b = F.mse_loss(result, b)
        
        # Penalise if result is too far from both inputs
        # (but not too close - we want actual combination, not identity)
        min_dist = torch.min(dist_to_a, dist_to_b)
        max_dist = torch.max(dist_to_a, dist_to_b)
        
        # Sweet spot: not constant (min_dist > 0), not random (max_dist < threshold)
        return F.relu(0.3 - min_dist) + F.relu(max_dist - 0.7)


def train_epoch(model, loader, opt_op, opt_disc, device, law='associative', 
                λ_alg=1.0, λ_adv=0.1, λ_conserve=0.1, use_kernel=True):
    """One epoch of algebra learning
    
    Args:
        λ_conserve: Weight for minimal-change penalty (conservation law germ)
        use_kernel: Enforce algebraic law in latent space, not pixel space
    """
    model.train()
    total_alg, total_adv, total_disc, total_conserve = 0, 0, 0, 0
    
    for batch_idx, (data, _) in enumerate(loader):
        data = data.view(-1, 784).to(device)
        bs = data.size(0)
        
        # Need triples for associativity - split batch into thirds
        if bs < 6: continue
        third = bs // 3
        a, b, c = data[:third], data[third:2*third], data[2*third:3*third]
        
        # --- Train Discriminator ---
        opt_disc.zero_grad()
        with torch.no_grad():
            fake = model.compose(a, b)
        
        real_score = model.disc(a)
        fake_score = model.disc(fake)
        
        # Wasserstein-ish loss (spectral norm handles stability now)
        disc_loss = fake_score.mean() - real_score.mean()
        disc_loss.backward()
        opt_disc.step()
        
        # No more weight clipping - spectral norm does the job better
        
        # --- Train Operation ---
        opt_op.zero_grad()
        
        # Algebraic law loss (in latent space if use_kernel=True)
        alg_loss, left, right = model.algebraic_laws(a, b, c, law, use_kernel)
        
        # Adversarial loss - fool discriminator
        fake = model.compose(a, b)
        adv_loss = -model.disc(fake).mean()
        
        # Conservation penalty - prevent collapse to constant
        conserve_loss = model.minimal_change_penalty(a, b, fake)
        
        # Combined
        op_loss = λ_alg * alg_loss + λ_adv * adv_loss + λ_conserve * conserve_loss
        op_loss.backward()
        opt_op.step()
        
        total_alg += alg_loss.item()
        total_adv += adv_loss.item()
        total_disc += disc_loss.item()
        total_conserve += conserve_loss.item()
    
    n = len(loader)
    return total_alg/n, total_adv/n, total_disc/n, total_conserve/n


def visualise_operation(model, loader, device, save_path='algebra_output.png'):
    """Show what the learned operation actually does"""
    import matplotlib.pyplot as plt
    
    model.eval()
    data, _ = next(iter(loader))
    data = data.view(-1, 784).to(device)
    
    a, b = data[0:1], data[1:2]
    with torch.no_grad():
        result = model.compose(a, b)
    
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    
    axes[0].imshow(a.cpu().view(28, 28), cmap='gray')
    axes[0].set_title('a')
    axes[0].axis('off')
    
    axes[1].imshow(b.cpu().view(28, 28), cmap='gray')
    axes[1].set_title('b')
    axes[1].axis('off')
    
    axes[2].imshow(result.cpu().view(28, 28), cmap='gray')
    axes[2].set_title('a ∘ b')
    axes[2].axis('off')
    
    # Show associativity: (a∘b)∘c vs a∘(b∘c)
    c = data[2:3]
    with torch.no_grad():
        left = model.compose(model.compose(a, b), c)
        right = model.compose(a, model.compose(b, c))
    
    axes[3].imshow((left - right).abs().cpu().view(28, 28), cmap='hot')
    axes[3].set_title('|(a∘b)∘c - a∘(b∘c)|')
    axes[3].axis('off')
    
    plt.suptitle('Learned Algebraic Operation on MNIST')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved visualisation to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Learn algebraic structures from data')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--law', choices=['associative', 'commutative', 'anticommutative'], 
                        default='associative', help='Which algebraic law to enforce')
    parser.add_argument('--lambda-alg', type=float, default=1.0, help='Weight for algebra loss')
    parser.add_argument('--lambda-adv', type=float, default=0.1, help='Weight for adversarial loss')
    parser.add_argument('--lambda-conserve', type=float, default=0.1, 
                        help='Weight for conservation penalty (prevents collapse)')
    parser.add_argument('--no-kernel', action='store_true',
                        help='Disable kernel trick (enforce law in pixel space - may cause grey mush)')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Learning {args.law} algebra over MNIST")
    print(f"Kernel trick: {'OFF (pixel space)' if args.no_kernel else 'ON (latent space)'}")
    
    # Data
    transform = transforms.ToTensor()
    train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    
    # Model
    model = AlgebraGAN(dim=784).to(device)
    opt_op = torch.optim.Adam(model.op.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_disc = torch.optim.Adam(model.disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
    
    # Train
    print("\nEpoch | Algebra Loss | Adv Loss | Disc Loss | Conserve")
    print("-" * 60)
    
    for epoch in range(1, args.epochs + 1):
        alg, adv, disc, conserve = train_epoch(
            model, loader, opt_op, opt_disc, device, 
            args.law, args.lambda_alg, args.lambda_adv, 
            args.lambda_conserve, use_kernel=not args.no_kernel
        )
        print(f"{epoch:5d} | {alg:12.6f} | {adv:8.4f} | {disc:9.4f} | {conserve:8.4f}")
    
    # Save and visualise
    Path('outputs').mkdir(exist_ok=True)
    torch.save(model.state_dict(), 'outputs/algebra_gan.pt')
    print("\nSaved model to outputs/algebra_gan.pt")
    
    visualise_operation(model, loader, device, 'outputs/algebra_output.png')
    
    # Bonus: show what 3∘4 looks like
    print("\n--- Probing the learned algebra ---")
    model.eval()
    data, labels = next(iter(loader))
    data = data.view(-1, 784).to(device)
    
    # Find a 3 and a 4
    threes = data[labels == 3][:1]
    fours = data[labels == 4][:1]
    if len(threes) > 0 and len(fours) > 0:
        with torch.no_grad():
            three_four = model.compose(threes, fours)
        print("Computed 3 ∘ 4 - check outputs/algebra_output.png for visualisation")


if __name__ == '__main__':
    main()
