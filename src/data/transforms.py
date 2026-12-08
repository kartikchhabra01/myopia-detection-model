"""Configurable, opt-in image transformations for the manifest dataset."""

from collections.abc import Callable, Mapping

from torchvision import transforms


def build_image_transform(config: Mapping[str, object] | None = None) -> Callable:
    """Build RGB-to-tensor transforms; no augmentation/normalization by default.

    ``image_size`` is [height, width]. ``horizontal_flip_probability`` is
    optional and defaults to zero; optional ``rotation_degrees`` and
    ``zoom_scale`` add random affine augmentation. ``normalize`` can be null
    or an object with three-channel ``mean`` and positive ``std`` values. The
    default size is the audited 224x224 shape.
    """
    config = config or {}
    image_size = config.get("image_size", [224, 224])
    if (not isinstance(image_size, (list, tuple)) or len(image_size) != 2
            or any(type(value) is not int or value <= 0 for value in image_size)):
        raise ValueError("image_size must contain two positive integers [height, width]")

    flip_probability = config.get("horizontal_flip_probability", 0.0)
    if (isinstance(flip_probability, bool) or not isinstance(flip_probability, (int, float))
            or not 0.0 <= flip_probability <= 1.0):
        raise ValueError("horizontal_flip_probability must be between 0 and 1")

    ops: list[Callable] = [transforms.Resize(tuple(image_size))]
    if flip_probability:
        ops.append(transforms.RandomHorizontalFlip(p=float(flip_probability)))
    rotation_degrees = config.get("rotation_degrees", 0)
    if (isinstance(rotation_degrees, bool) or not isinstance(rotation_degrees, (int, float))
            or float(rotation_degrees) < 0):
        raise ValueError("rotation_degrees must be a non-negative number")
    zoom_scale = config.get("zoom_scale")
    if zoom_scale is not None:
        if (not isinstance(zoom_scale, (list, tuple)) or len(zoom_scale) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in zoom_scale)
                or float(zoom_scale[0]) <= 0 or float(zoom_scale[0]) > float(zoom_scale[1])):
            raise ValueError("zoom_scale must be two positive numbers in ascending order")
    if rotation_degrees or zoom_scale is not None:
        ops.append(transforms.RandomAffine(
            degrees=float(rotation_degrees),
            scale=tuple(float(v) for v in zoom_scale) if zoom_scale is not None else None,
        ))
    ops.append(transforms.ToTensor())

    normalization = config.get("normalize")
    if normalization is not None:
        if not isinstance(normalization, Mapping):
            raise ValueError("normalize must be null or an object containing mean and std")
        mean, std = normalization.get("mean"), normalization.get("std")
        if (not isinstance(mean, (list, tuple)) or not isinstance(std, (list, tuple))
                or len(mean) != 3 or len(std) != 3
                or any(not isinstance(v, (int, float)) for v in (*mean, *std))
                or any(float(v) <= 0 for v in std)):
            raise ValueError("normalize mean and std must each contain 3 numbers; std must be positive")
        ops.append(transforms.Normalize(tuple(mean), tuple(std)))
    return transforms.Compose(ops)
