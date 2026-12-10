from __future__ import annotations

from io import BytesIO
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


CLASSES = ("defect_a", "defect_b", "defect_c", "defect_d")
MODEL_NAMES = (
    "custom_unet",
    "unet_effnet_b3",
    "unet_effnet_b4",
    "unetpp_effnet_b3",
)
INPUT_SIZE = (800, 128)
MEAN = 0.449
STD = 0.226


def double_conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    def __init__(self, widths: tuple[int, ...]) -> None:
        super().__init__()
        channels = (1,) + widths
        self.blocks = nn.ModuleList(
            [double_conv(channels[i], channels[i + 1]) for i in range(len(widths))]
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        skips = []
        for i, block in enumerate(self.blocks):
            x = block(x) if i == 0 else block(self.pool(x))
            skips.append(x)
        return skips


class Decoder(nn.Module):
    def __init__(self, widths: tuple[int, ...]) -> None:
        super().__init__()
        reversed_widths = widths[::-1]
        self.ups = nn.ModuleList(
            [
                nn.ConvTranspose2d(reversed_widths[i], reversed_widths[i + 1], 2, stride=2)
                for i in range(len(reversed_widths) - 1)
            ]
        )
        self.blocks = nn.ModuleList(
            [
                double_conv(reversed_widths[i + 1] * 2, reversed_widths[i + 1])
                for i in range(len(reversed_widths) - 1)
            ]
        )

    def forward(self, skips: list[torch.Tensor]) -> torch.Tensor:
        x = skips[-1]
        for up, block, skip in zip(self.ups, self.blocks, skips[-2::-1]):
            x = block(torch.cat([up(x), skip], dim=1))
        return x


class EncoderDecoderUNet(nn.Module):
    def __init__(
        self, widths: tuple[int, ...] = (16, 32, 64, 128, 256), classes: int = 4
    ) -> None:
        super().__init__()
        self.encoder = Encoder(widths)
        self.decoder = Decoder(widths)
        self.segmentation_head = nn.Conv2d(widths[0], classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.segmentation_head(self.decoder(self.encoder(x)))


class ModelWrapper(nn.Module):
    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.net = network
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def build_model(name: str) -> nn.Module:
    if name == "custom_unet":
        network = EncoderDecoderUNet()
    elif name in MODEL_NAMES:
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise RuntimeError(
                "Install the app dependencies from requirements.txt to use this model."
            ) from exc

        if name == "unet_effnet_b3":
            network = smp.Unet(
                encoder_name="efficientnet-b3", encoder_weights=None, in_channels=1, classes=4
            )
        elif name == "unet_effnet_b4":
            network = smp.Unet(
                encoder_name="efficientnet-b4", encoder_weights=None, in_channels=1, classes=4
            )
        else:
            network = smp.UnetPlusPlus(
                encoder_name="efficientnet-b3", encoder_weights=None, in_channels=1, classes=4
            )
    else:
        raise ValueError(f"Unknown model architecture: {name}")
    return ModelWrapper(network)


def _read_state_dict(checkpoint: bytes) -> dict[str, torch.Tensor]:
    state = torch.load(BytesIO(checkpoint), map_location="cpu", weights_only=True)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict) or not state:
        raise ValueError("The checkpoint does not contain a model state dictionary.")
    if not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ValueError("The checkpoint contains unsupported non-tensor values.")

    return {
        key.removeprefix("module."): value
        for key, value in state.items()
    }


def load_model(name: str, checkpoint: bytes, device: torch.device) -> nn.Module:
    model = build_model(name)
    model.load_state_dict(_read_state_dict(checkpoint), strict=True)
    return model.to(device).eval()


def preprocess_image(image: Image.Image) -> torch.Tensor:
    grayscale = image.convert("L").resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)


@torch.inference_mode()
def predict_probabilities(
    model: nn.Module, image_tensor: torch.Tensor, device: torch.device, use_tta: bool
) -> np.ndarray:
    image_tensor = image_tensor.to(device)
    views = (None, -1, -2) if use_tta else (None,)
    total = None

    for dim in views:
        view = image_tensor if dim is None else image_tensor.flip(dim)
        probabilities = torch.sigmoid(model(view).float())
        if dim is not None:
            probabilities = probabilities.flip(dim)
        total = probabilities if total is None else total + probabilities

    return (total / len(views))[0].cpu().numpy()


def make_masks(
    probabilities: np.ndarray,
    thresholds: dict[str, float],
    minimum_areas: dict[str, int],
) -> dict[str, np.ndarray]:
    masks = {}
    for index, defect in enumerate(CLASSES):
        mask = probabilities[index] >= thresholds[defect]
        if int(mask.sum()) < minimum_areas[defect]:
            mask[:] = False
        masks[defect] = mask
    return masks


def rle_encode(mask: np.ndarray) -> str:
    pixels = np.concatenate(
        ([0], np.asarray(mask, dtype=np.uint8).flatten(order="F"), [0])
    )
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(map(str, runs))


def color_overlay(
    image: Image.Image, masks: dict[str, np.ndarray]
) -> Image.Image:
    colors = (
        (255, 68, 68),
        (48, 190, 110),
        (65, 130, 255),
        (255, 190, 40),
    )
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    overlay = base.copy()
    for defect, color in zip(CLASSES, colors):
        mask = Image.fromarray(masks[defect]).resize(
            image.size, Image.Resampling.NEAREST
        )
        selected = np.asarray(mask, dtype=bool)
        overlay[selected] = overlay[selected] * 0.45 + np.asarray(color) * 0.55
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def mask_image(mask: np.ndarray, size: tuple[int, int]) -> Image.Image:
    return Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)
