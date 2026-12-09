"""
MRI augmentation (Section 4.2):
  - Coronal-view flipping (flip along axis=2 in RAS orientation)
  - Gaussian noise injection
"""
import numpy as np


class MRIAugmentation:
    """
    Callable augmentation for (1, D, H, W) numpy float32 MRI volumes.

    Args:
        flip_prob:  probability of left–right flip along the coronal axis
        noise_std:  standard deviation of additive Gaussian noise
    """

    def __init__(self, flip_prob: float = 0.5, noise_std: float = 0.01):
        self.flip_prob = flip_prob
        self.noise_std = noise_std

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
        Args:
            img: (1, D, H, W) float32
        Returns:
            augmented (1, D, H, W) float32
        """
        # Coronal flip: axis 2 corresponds to H (anterior–posterior in RAS)
        if self.flip_prob > 0 and np.random.rand() < self.flip_prob:
            img = np.flip(img, axis=2).copy()

        # Gaussian noise
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std, img.shape).astype(np.float32)
            img = np.clip(img + noise, 0.0, 1.0)

        return img
