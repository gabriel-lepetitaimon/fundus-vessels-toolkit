from __future__ import annotations

from contextlib import contextmanager
import warnings
from pathlib import Path
from typing import Literal, Mapping, Sequence, TypeAlias

import numpy as np
import numpy.typing as npt

type NumpyDict = dict[str, "np.ndarray | NumpyDict"]

SEP = "/"


def save_numpy_dict(
    data_dict: NumpyDict,
    file_path: str | Path,
    compress=False,
    on_exists: Literal["raise", "warn", "skip", "overwrite"] = "warn",
    allow_pickle: bool = False,
):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if file_path.exists():
        if on_exists == "raise":
            raise FileExistsError(f"File {file_path} already exists.")
        elif on_exists == "warn":
            warnings.warn(f"File {file_path} already exists and will be overwritten.", stacklevel=2)
        elif on_exists == "skip":
            return

    def recursive_flatten_dict(d, parent_key=""):
        items = []
        for k, v in d.items():
            assert SEP not in k, f"Separator '{SEP}' is not allowed in keys, but found in '{k}'"
            new_key = parent_key + SEP + k if parent_key else k
            if isinstance(v, dict):
                items.extend(recursive_flatten_dict(v, new_key).items())
            else:
                items.append((new_key, v))
        return dict(items)

    if not compress:
        np.savez(file_path, **recursive_flatten_dict(data_dict), allow_pickle=allow_pickle)
    else:
        np.savez_compressed(file_path, **recursive_flatten_dict(data_dict), allow_pickle=allow_pickle)


def load_numpy_dict(file_path: str | Path | NumpyDict, legacy: bool = False) -> NumpyDict:
    if isinstance(file_path, dict):
        return file_path
    temp_modules = {}
    if legacy:
        from fundus_toolkits.utils.deprecated import geometric
        from fundus_vessels_toolkit.vascular_data_objects.deprecated import vbranch_geodata, vgeometric_data

        temp_modules = {
            "fundus_toolkits.utils.geometric": geometric,
            "fundus_vessels_toolkit.vascular_data_objects.vgeometric_data": vgeometric_data,
            "fundus_vessels_toolkit.vascular_data_objects.vbranch_geodata": vbranch_geodata,
        }
    else:
        data = np.load(file_path, allow_pickle=False)

    with temp_sys_modules(temp_modules):
        data = np.load(file_path, allow_pickle=True)
        data_dict = {}
        for k, v in data.items():
            keys = k.split(SEP)
            d = data_dict
            for key in keys[:-1]:
                d = d.setdefault(key, {})
            d[keys[-1]] = v

    return data_dict


def pandas_to_numpy_dict(data_frame) -> NumpyDict:
    return {col: data_frame[col].to_numpy() for col in data_frame.columns}


def load_av(file, av_inverted=False, pad=None):
    from glakit.safe_import import cv2

    av_color = cv2.imread(str(file))
    if av_color is None:
        raise ValueError(f"Could not load image from {file}")

    av = np.zeros(av_color.shape[:2], dtype=np.uint8)  # Unknown
    v = av_color.mean(axis=2) > 10
    a = av_color[:, :, 2] > av_color[:, :, 0]
    if av_inverted:
        a = ~a
    av[v & a] = 1  # Artery
    av[v & ~a] = 2  # Vein

    if pad is not None:
        av = np.pad(av, pad, mode="constant", constant_values=0)
    return av


def load_image(
    path: str | Path, binarize=False, resize=None, pad=None, cast_to_float=True, keep_alpha=False
) -> np.ndarray:
    from glakit.safe_import import cv2

    from .image import resize as resize_image

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not load image from {path}")

    if img.ndim == 3:
        if img.shape[2] == 4:
            if keep_alpha:
                img = img[:, :, [2, 1, 0, 3]]  # BGRA to RGBA
            else:
                img = img[:, :, :3]
                img = img[:, :, ::-1]
        else:
            img = img[:, :, ::-1]  # BGR to RGB

    if img is None:
        raise ValueError(f"Could not load image from {path}")

    if resize is not None:
        img = resize_image(img, resize)

    if binarize:
        img = img.mean(axis=2) > 127 if img.ndim == 3 else img > 127
    elif cast_to_float:
        img = img.astype(float) / 255

    if pad is not None:
        if isinstance(pad, int):
            pad = ((pad, pad), (pad, pad))
        elif isinstance(pad, tuple) and all(isinstance(_, int) for _ in pad) and len(pad) == 2:
            pad = (pad, pad)
        img = np.pad(img, pad, mode="constant", constant_values=0)

    return img


ColorSpec: TypeAlias = str | tuple[int, int, int] | tuple[float, float, float]


def parse_color(color: ColorSpec) -> npt.NDArray[np.uint8]:
    if isinstance(color, str):
        from coloraide import Color

        return np.array([(c * 255) for c in Color(color).convert("srgb").coords()], dtype=np.uint8)
    elif isinstance(color, tuple) and len(color) == 3:
        if all(isinstance(c, float) for c in color):
            return (np.clip(color, 0, 1) * 255).astype(np.uint8)
        elif all(isinstance(c, int) for c in color):
            return np.clip(color, 0, 255).astype(np.uint8)
    raise ValueError(f"Invalid color specification: {color}")


def load_label_image(
    path: str | Path, labels: Mapping[int, ColorSpec] | Sequence[ColorSpec | None], resize=None, pad=None
) -> npt.NDArray[np.uint8]:
    if isinstance(labels, Mapping):
        colors = []
        labels_mapping = []
        for label, color in labels.items():
            if color is not None:
                colors.append(parse_color(color))
                labels_mapping.append(label)
        labels_mapping = np.array(labels_mapping, dtype=np.uint8)
        colors = np.array(colors, dtype=np.uint8)
    elif isinstance(labels, Sequence):
        colors = []
        labels_mapping = []
        for i, label in enumerate(labels):
            if label is not None:
                colors.append(parse_color(label))
                labels_mapping.append(i)
        labels_mapping = np.array(labels_mapping, dtype=np.uint8)
        colors = np.array(colors, dtype=np.uint8)
    else:
        raise ValueError(f"Invalid labels specification: {labels}")

    img = load_image(path, binarize=False, resize=resize, pad=pad, cast_to_float=False)
    if img.ndim == 2:
        img = img[:, :, None]
    img = img.transpose(2, 0, 1)[None]  # HWC to BCHW
    return labels_mapping[np.linalg.norm(img - colors[:, :, None, None], axis=1).argmin(axis=0)]


def save_label_image(label_img: npt.NDArray[np.uint8], path: str | Path, colors: dict[int, ColorSpec]):
    from glakit.safe_import import cv2

    img = np.zeros((*label_img.shape, 3), dtype=np.uint8)
    for label, color in colors.items():
        img[label_img == label] = parse_color(color)
    img = img[:, :, ::-1]  # RGB to BGR

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


@contextmanager
def temp_sys_modules(module_mapping):
    """Redirige temporairement des noms de modules dans sys.modules."""
    import sys

    originals = {}
    for old_name, new_module in module_mapping.items():
        if old_name in sys.modules:
            originals[old_name] = sys.modules[old_name]
        sys.modules[old_name] = new_module
    try:
        yield
    finally:
        # Restauration de l'état initial
        for old_name in module_mapping:
            if old_name in originals:
                sys.modules[old_name] = originals[old_name]
            else:
                sys.modules.pop(old_name, None)
