"""Sanity checks for Person 2's models. Run all of them with run_checks()."""
import matplotlib.pyplot as plt
import torch

from .augment import augment_batch
from .models import VARIANTS, BlurPool, make_model


def stripe_test():
    """Push thin stripes, and the same stripes moved one pixel, through two downsamplers.

    Returns a dict of 2-D arrays. Keeping every other pixel turns the stripes
    into solid black or solid white depending on the one-pixel move. BlurPool
    turns both into the same flat gray, which is the honest answer.
    """
    row = torch.tensor([0.0, 1.0] * 8)                       # 16 pixels: 0 1 0 1 ...
    stripes = row.expand(4, -1).reshape(1, 1, 4, 16)         # vertical stripes, 4 rows tall
    moved = torch.roll(stripes, shifts=1, dims=-1)           # 1 0 1 0 ...
    blurpool = BlurPool(1)
    out = {}
    with torch.no_grad():
        for name, image in (("stripes", stripes), ("moved one pixel", moved)):
            out[(name, "input")] = image[0, 0]
            out[(name, "keep every other pixel")] = image[0, 0, ::2, ::2]
            out[(name, "BlurPool")] = blurpool(image)[0, 0]
    return out


def check_stripes():
    out = stripe_test()
    naive_a = out[("stripes", "keep every other pixel")]
    naive_b = out[("moved one pixel", "keep every other pixel")]
    blur_a = out[("stripes", "BlurPool")]
    blur_b = out[("moved one pixel", "BlurPool")]
    assert torch.all(naive_a == 0) and torch.all(naive_b == 1), "naive downsampling should flip"
    assert torch.allclose(blur_a, torch.full_like(blur_a, 0.5)), blur_a
    assert torch.allclose(blur_b, blur_a), "BlurPool output should not depend on the one-pixel move"
    print("Stripe test passed: every-other-pixel flips 0 -> 1, BlurPool gives 0.5 both times.")


def plot_stripe_test(path=None):
    """Draw the stripe test as a 2 x 3 grid and optionally save it as a PNG."""
    out = stripe_test()
    rows = ("stripes", "moved one pixel")
    cols = ("input", "keep every other pixel", "BlurPool")
    fig, axes = plt.subplots(2, 3, figsize=(9, 3.2), gridspec_kw={"width_ratios": [2, 1, 1]})
    for r, row in enumerate(rows):
        for c, col in enumerate(cols):
            ax = axes[r, c]
            image = out[(row, col)].numpy()
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col, fontsize=11)
            if c == 0:
                ax.set_ylabel(row, fontsize=11)
            if c > 0:
                ax.set_xlabel(f"every value = {image.mean():.2f}", fontsize=9)
    fig.suptitle("A one-pixel move flips plain downsampling of thin stripes but not BlurPool",
                 fontsize=11)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def check_models(image_size: int = 128):
    """Every variant maps [N, 1, 128, 128] to [N, 10] with identical trainable parameters."""
    x = torch.rand(2, 1, image_size, image_size)
    counts = {}
    for variant in VARIANTS:
        torch.manual_seed(0)
        model = make_model(variant).eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 10), (variant, out.shape)
        counts[variant] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{variant:10s} output {tuple(out.shape)}, trainable parameters {counts[variant]:,}")
    assert len(set(counts.values())) == 1, counts
    print("All variants have the same trainable parameters.")


def check_feature_sizes(image_size: int = 128):
    """Plain and BlurPool ResNet-18 produce the same feature map sizes at every stage."""
    x = torch.rand(1, 1, image_size, image_size)
    sizes = {}
    for variant in ("plain", "blurpool"):
        model = make_model(variant).eval()
        h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        stages = [tuple(h.shape[-2:])]
        for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
            h = layer(h)
            stages.append(tuple(h.shape[-2:]))
        sizes[variant] = stages
    assert sizes["plain"] == sizes["blurpool"], sizes
    print(f"Feature map sizes match: {sizes['plain']}")


def check_augment():
    """Augmentation keeps shape and range, and the same seed repeats exactly."""
    images = torch.rand(4, 1, 128, 128)
    a = augment_batch(images, torch.Generator().manual_seed(0))
    b = augment_batch(images, torch.Generator().manual_seed(0))
    c = augment_batch(images, torch.Generator().manual_seed(1))
    assert a.shape == images.shape and a.min() >= 0 and a.max() <= 1
    assert torch.equal(a, b) and not torch.equal(a, c)
    print("Augmentation keeps shape and [0, 1] range, and repeats exactly for a fixed seed.")


def check_deterministic_backward():
    """One training step for each variant runs with deterministic algorithms turned on."""
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.rand(4, 1, 128, 128, device=device)
    y = torch.randint(0, 10, (4,), device=device)
    for variant in VARIANTS:
        torch.manual_seed(0)
        model = make_model(variant).to(device).train()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
    print(f"A training step works for every variant with deterministic algorithms on {device}.")


def run_checks(figure_path=None):
    check_stripes()
    check_models()
    check_feature_sizes()
    check_augment()
    check_deterministic_backward()
    if figure_path is not None:
        plot_stripe_test(figure_path)
        print(f"Saved {figure_path}")
