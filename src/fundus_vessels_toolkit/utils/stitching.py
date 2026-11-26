from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from glakit.geometry import IntRect
from glakit.typing import Float2DArray, Float2DArrayLike, Float3DArray, Float3DArrayLike, as_float_2d, as_float_3d

from fundus_toolkits.transform import Transform


def stitch_images(
    images: Sequence[Float3DArrayLike],
    transforms: Sequence[Transform | None],
    masks: Sequence[Float2DArrayLike] | None = None,
    max_size: tuple[int, int] | None = (3000, 3000),
    return_stitch_domain: bool = False,
    return_warped_domains: bool = False,
) -> (
    Float3DArray
    | tuple[Float3DArray, IntRect]
    | tuple[Float3DArray, list[IntRect]]
    | tuple[Float3DArray, IntRect, list[IntRect]]
):
    """
    Stitch images together using the provided transformations.

    Parameters
    ----------
    images : Iterable[np.ndarray]
        The images to stitch.

    transforms : Iterable[np.ndarray]
        The transformations to apply to each image.

    masks : Iterable[np.ndarray] | None, optional
        The masks to apply to weight each pixel of each image in the final stitched image. By default None.

    max_size : tuple[int, int] | None, optional
        The maximum size of the stitched image. By default (3000, 3000).

    return_stitched_domain : bool, optional
        Whether to return the domain of the stitched image. By default False.

    return_warped_domains : bool, optional
        Whether to return the domain of each warped image. By default False.

    Returns
    -------
    Float3DArray
        The stitched image.

    IntRect
        The domain of the stitched image if ``return_warped_domain`` is True.

    tuple[IntRect]
        The domain of each warped image if ``return_warped_domains`` is True.
    """
    masks_: list[Float2DArray | None]
    if masks is None:
        masks_ = [None] * len(images)
    else:
        all_masks = as_float_3d(masks)
        if all_masks.shape[0] == 1:
            masks_ = [all_masks[0]] * len(images)
        else:
            masks_ = list(all_masks)

    images_ = [as_float_3d(img) for img in images]

    # Get the size of the stitched image
    warped_rects: list[IntRect] = []
    transforms = [Transform.identity() if T is None else T for T in transforms]
    for img, T in zip(images_, transforms, strict=True):
        src_domain = IntRect(img.shape[:2])
        warped_rects.append(T.transform_domain(src_domain))

    stitched_domain = IntRect.union(*warped_rects).as_outer_int()
    if max_size is not None and stitched_domain.size not in IntRect(max_size):
        center0 = transforms[0].transform_domain(IntRect(images_[0].shape[:2])).center.round()
        stitched_domain = stitched_domain & IntRect.from_center(center0, max_size)

    warped_rects = [(_ & stitched_domain) - stitched_domain.top_left for _ in warped_rects]

    # Create the stitched image
    stitched = np.zeros(stitched_domain.to_shape() + images_[0].shape[2:], dtype=images_[0].dtype)
    stitched_w = np.zeros(stitched_domain.size, dtype=np.float32)

    for img, T, mask, warped_rect in zip(images_, transforms, masks_, warped_rects, strict=True):
        src_domain = IntRect(img.shape[:2]) - stitched_domain.top_left
        # Warp the image
        mask = np.ones(img.shape[:2], dtype=np.float32) if mask is None else mask.astype(dtype=np.float32)
        img_warped, _ = T.warp(img.astype(np.float32), src_domain.top_left, warped_rect)
        mask_warped, _ = T.warp(mask, src_domain.top_left, warped_rect)

        # Apply the mask to the image
        img_warped = img_warped * mask_warped[..., None]

        # Add the warped image to the stitched image
        stitched[warped_rect.slice()] += img_warped
        stitched_w[warped_rect.slice()] += 1 if mask is None else mask_warped

    # Normalize the stitched image
    non_zero = stitched_w > 0
    if stitched.ndim == 2:
        stitched[non_zero] = stitched[non_zero] / stitched_w[non_zero]
    else:
        for c in range(stitched.shape[2]):
            stitched[non_zero, c] = stitched[non_zero, c] / stitched_w[non_zero]
    if not any((return_stitch_domain, return_warped_domains)):
        return stitched

    out = (stitched,)
    if return_stitch_domain:
        out = out + (stitched_domain,)
    if return_warped_domains:
        out = out + (warped_rects,)
    return out  # type: ignore


def fundus_circular_fuse_mask(fundus_or_mask: npt.NDArray[np.float32 | np.bool_]):
    fundus_or_mask = np.asarray(fundus_or_mask)
    if fundus_or_mask.dtype != bool:
        if fundus_or_mask.ndim == 3:
            from .fundus import fundus_ROI

            mask = fundus_ROI(fundus_or_mask)
        elif fundus_or_mask.ndim == 2:
            return fundus_or_mask
        else:
            raise ValueError("The input must be a fundus image or a mask.")
    else:
        mask = fundus_or_mask

    # Evaluate the mask radius and center
    mask_left = np.min(np.argmax(mask, axis=1))
    mask_right = mask.shape[1] - np.min(np.argmax(mask[:, ::-1], axis=1))
    mask_top = np.min(np.argmax(mask, axis=0))
    mask_bottom = mask.shape[0] - np.min(np.argmax(mask[::-1, :], axis=0))

    mask_center = np.array([(mask_top + mask_bottom) / 2, (mask_left + mask_right) / 2])
    mask_radius = max(mask_right - mask_left, mask_bottom - mask_top) / 2

    # Compute a gaussian centered on the mask center
    y, x = np.indices(mask.shape)
    std = mask_radius / 3
    weights = np.exp(-((y - mask_center[0]) ** 2 + (x - mask_center[1]) ** 2) / (2 * std**2))

    return weights * mask
