"""A rough estimate of how long a training takes on Expanse, made before it
starts, so that one expected to take longer than settings.max_training_days
can be refused (nas_runner).

Time = epochs x the dataset's training images / images trained per second.
The speed comes from measurements on an Expanse GPU node like the training
jobs' (one V100, 12 cores), with the search page's training settings:
  - the GPU's training speed for the search's picks at several budgets,
    which falls close to a straight line in their FLOPs (SECONDS_PER_IMAGE);
  - how fast the 4 processes training uses load and augment images
    (LOADER_IMAGES_PER_SECOND), which training can't outrun;
  - reading the images from Expanse's shared disk, which slowed a real
    100-epoch training by a little more (SHARED_DISK).
Queue waits aren't included: they can't be predicted.
"""

from __future__ import annotations

import math

# Measured once, in Nov 2026, with made-up batches: the search's picks for
# Jetson budgets of 10 to 45 ms (1.2 to 5.4 GFLOPs) trained at 427 down to 88
# images/s, within 14% of this line. Seconds the GPU takes to train one
# image: a + b x the architecture's GFLOPs.
SECONDS_PER_IMAGE = (0.000137, 0.002013)
# Measured the same day on images of the ImageNet subset in dataset 57, which
# are small; larger images load more slowly.
LOADER_IMAGES_PER_SECOND = 1110.0
# Training job 16 (Nov 2026) averaged 186 images/s over 18 epochs, reading
# from the shared disk; the same architecture trains at 233 images/s with the
# images on the node's own disk.
SHARED_DISK = 186 / 233


def images_per_second(flops: float) -> float:
    """Images trained per second, for an architecture of `flops` FLOPs per image."""
    a, b = SECONDS_PER_IMAGE
    return min(1 / (a + b * flops / 1e9), LOADER_IMAGES_PER_SECOND) * SHARED_DISK


def hours(epochs: int, train_images: int, flops: float) -> float:
    """The estimated training time, in hours."""
    return epochs * train_images / images_per_second(flops) / 3600


def max_epochs(train_images: int, flops: float, max_hours: float) -> int:
    """The most epochs whose estimated time fits in `max_hours`."""
    return math.floor(max_hours * 3600 * images_per_second(flops) / train_images)
