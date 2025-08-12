# Conditional GAN on MNIST

This repository contains a hands‑on implementation of a **conditional GAN (cGAN)** that learns to generate MNIST digits while conditioning on a target label.  Along the way it also trains a small classifier to measure how faithfully the generator embeds the desired label in its samples.

## Project goals

* Build helper functions for one‑hot encoding, expanding labels into *class planes* for the discriminator and creating output directories.
* Train a lightweight convolutional classifier on the MNIST dataset.  Its sole job is to assess whether generated digits match the intended class.
* Design and implement a conditional GAN:
  * **Generator** – takes random noise `z` and a class label as inputs and produces a `28×28` grayscale digit image.
  * **Discriminator** – receives an image and a class label and learns to decide whether the image is real (from MNIST) or fake (from the generator).
* Train the cGAN using adversarial losses and periodically save model checkpoints and sample grids.
* Compute a *label fidelity* metric: how often the classifier correctly recognizes the generator’s output as the intended digit.

## Setup and dependencies

The notebook installs the minimal dependencies via pip:

```bash
pip install torch torchvision matplotlib
```

Training was done on Python 3.9 with PyTorch 2.  The code automatically downloads the MNIST dataset from TorchVision and writes results under the `outputs/` directory.

## MNIST data pipeline

MNIST is composed of 70 000 images of handwritten digits (`28×28` pixels, grayscale).  A simple `transforms.ToTensor()` converts each image to a float tensor in `[0,1]`, and `Normalize((0.5,), (0.5,))` rescales it to roughly `[-1,1]` – matching the range of the generator’s output.  Data loaders shuffle batches and drop the last incomplete batch for convenience.

## A small MNIST classifier

Before training the GAN, a small CNN is trained to ~99 % accuracy on MNIST.  It is later used to measure whether the generator embeds the correct label in its output.  The classifier architecture is intentionally lightweight to speed up training:

```python
class SmallMNISTClassifier(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)  # 1→32 channels
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1) # 32→64 channels
        self.pool  = nn.MaxPool2d(2)                 # downsample 28→14→7
        self.fc1   = nn.Linear(64 * 7 * 7, 128)
        self.fc2   = nn.Linear(128, n_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

```

Training uses the `CrossEntropyLoss` and the Adam optimizer.  The best model (based on test accuracy) is saved to `outputs/classifier.pt`.  A typical training run prints train/test accuracy per epoch and achieves over `0.99` accuracy in a few epochs.

## Helper functions

Several utility functions simplify conditioning and evaluation:

* **`one_hot(y, n_classes)`** – converts integer labels to one‑hot vectors of length `n_classes`.
* **`class_channel_map(y, num_classes, h, w)`** – expands a batch of integer labels into a stack of `num_classes` binary “plane” maps of shape `(batch, num_classes, h, w)`.  When concatenated with the input image, these planes tell the discriminator which class to look for.
* **`make_dir(path)`** – ensures that the specified directory exists.
* **`sample_fixed_grid(G, device, z_dim, n_classes, n_per_class)`** – draws one latent vector per class and generates a fixed grid of samples; useful for monitoring how well the generator covers all digit categories.
* **`compute_label_fidelity(classifier, imgs, intended, device)`** – runs the classifier on a batch of generated images and reports the fraction of predictions equal to the intended labels.  This metric quantifies how faithfully the generator conditions on the class.

## Conditional GAN architecture

### Generator

The generator takes a random vector `z ∈ ℝ^{z_dim}` and a class label `y ∈ {0,…,9}`.  It concatenates `z` with a one‑hot encoding of `y`, then projects and upsamples the result through fully connected and transposed convolutional layers:

```python
class Generator(nn.Module):
    def __init__(self, z_dim=100, n_classes=10):
        super().__init__()
        in_dim = z_dim + n_classes
        # project and reshape to 7×7×256
        self.fc   = nn.Linear(in_dim, 256 * 7 * 7)
        self.bn1d = nn.BatchNorm1d(256 * 7 * 7)
        # series of ConvTranspose2d layers to upsample to 28×28
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 7→14
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 14→28
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 1, 3, padding=1),                        # output channel
            nn.Tanh(),                                             # [-1,1] output
        )

    def forward(self, z, y):
        y_oh = one_hot(y, self.n_classes)
        x = torch.cat([z, y_oh], dim=1)
        x = F.relu(self.bn1d(self.fc(x)))
        x = x.view(x.size(0), 256, 7, 7)
        return self.deconv(x)
```

The generator returns images with pixel values in `[-1,1]`.  Conditioning ensures that the latent noise and class information jointly influence the output; for example, if `y=3`, the generator learns to produce shapes resembling the digit “3.”

### Discriminator

The discriminator receives both the image and the desired label.  Instead of concatenating the label vector with the latent noise, it expands the label into **label planes**—`num_classes` binary maps with ones at the channel corresponding to the label and zeros elsewhere.  These planes are concatenated with the input image along the channel dimension:

```python
class Discriminator(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        in_ch = 1 + n_classes  # image channel + label planes
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, stride=2, padding=1),  # 28→14
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),    # 14→7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),
        )
        self.fc = nn.Linear(128 * 7 * 7, 1)

    def forward(self, x, y):
        y_maps = class_channel_map(y, num_classes=self.n_classes,
                                   h=x.size(2), w=x.size(3)).to(x.dtype)
        x_cond = torch.cat([x, y_maps], dim=1)
        h = self.net(x_cond)
        h = h.view(h.size(0), -1)
        return self.fc(h).squeeze(1)  # raw real/fake logit
```

The output is a single logit per sample.  During training, logits are passed through a binary cross‑entropy loss with target `1` for real images and `0` for fakes.

## Training procedure

Training alternates between updating the discriminator and the generator on each batch:

1. **Discriminator step**
   * Draw a batch of real images `real` and their labels `y` from the data loader.
   * Sample noise `z` and generate fake images `fake = G(z, y)`; detach `fake` so gradients don’t flow into the generator when training the discriminator.
   * Compute the discriminator loss as

     
     
     
   * Back‑propagate and update `D` via the Adam optimizer.

2. **Generator step**
   * Draw a fresh batch of noise `z`.
   * Generate fakes `fake = G(z, y)`.
   * Compute the generator loss by pretending the fakes are real (`target=1`) and back‑propagate through both `G` and `D`.
   * Update `G` via Adam.

Losses and sample grids are printed every few epochs.  At each sample interval the code generates a `10×10` grid by sampling each digit class ten times, saves it to `outputs/samples_epoch_XXX.png`, and (if the classifier is available) computes label fidelity.  Model weights are periodically saved to `outputs/generator.pt` and `outputs/discriminator.pt`.

## Label fidelity

Even if a generator learns to produce realistic digits, it might not always match the requested label.  Label fidelity measures how often a classifier recognizes the generator’s outputs as the intended class:

```python
def compute_label_fidelity(classifier, imgs, intended, device):
    classifier.eval()
    with torch.no_grad():
        logits = classifier(imgs.to(device))
        pred = logits.argmax(1).cpu()
    return (pred == intended).float().mean().item()
```

These accuracy values are appended to `outputs/label_fidelity.csv` alongside the epoch number and sample count.  High fidelity (close to 1.0) indicates that the generator has learned to properly condition on the label.

## Using the trained models

After training, you can generate digits of a specific class by sampling noise and passing a chosen label to the generator.  For example, to generate a batch of threes:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
z = torch.randn(16, 100, device=device)
y = torch.full((16,), 3, dtype=torch.long, device=device)  # label 3 for all
G = Generator().to(device)
G.load_state_dict(torch.load("outputs/generator.pt", map_location=device))
G.eval()
with torch.no_grad():
    samples = G(z, y)
```

The resulting tensor `samples` contains sixteen digit‑3 images with pixel values in `[-1,1]`.  To view them, rescale to `[0,1]` and plot using `matplotlib`.

## Outputs and artifacts

Training produces several useful files under the `outputs/` directory:

| File | Purpose |
|---|---|
| `classifier.pt` | Weights of the small classifier trained on MNIST. |
| `generator.pt` / `discriminator.pt` | Checkpoints of the cGAN models. |
| `samples_epoch_XXX.png` | Grids of generated digits saved at sampling epochs. |
| `label_fidelity.csv` | CSV log of label‑fidelity metrics per epoch. |

These artifacts allow you to resume training, evaluate fidelity, or visualize progress without retraining from scratch.

## Conclusion

This project demonstrates how conditioning can guide a generative adversarial network to produce class‑specific images.  By augmenting the latent noise with label information and supervising a discriminator that also sees the label, the generator learns to respect the requested class.  The included classifier and label‑fidelity metric provide quantitative feedback on how well the conditioning works.  While the example focuses on MNIST, the same ideas extend to more complex datasets and generative tasks.