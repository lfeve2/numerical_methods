"""Crop the uniform renderer border from full-domain PNG frames."""

import argparse
from pathlib import Path

from PIL import Image, ImageChops


def crop_to_content(image: Image.Image) -> Image.Image:
    """Return the image without the uniform border around its content."""
    image = image.convert("RGB")
    background = Image.new("RGB", image.size, image.getpixel((0, 0)))
    content_bounds = ImageChops.difference(image, background).getbbox()
    if content_bounds is None:
        raise ValueError("the image contains no pixels different from its corner")
    return image.crop(content_bounds)


def crop_frames(input_folder: Path, output_folder: Path, in_place: bool) -> int:
    """Crop every PNG below input_folder, preserving nested directories."""
    frames = sorted(input_folder.rglob("*.png"))
    if not frames:
        raise FileNotFoundError(f"No PNG frames found in '{input_folder}'")

    for source in frames:
        destination = source if in_place else output_folder / source.relative_to(input_folder)
        destination.parent.mkdir(parents=True, exist_ok=True)
        crop_to_content(Image.open(source)).save(destination)

    return len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove the uniform grey border from full-domain PNG frames."
    )
    parser.add_argument(
        "input_folder",
        nargs="?",
        type=Path,
        default=Path("plots/frames_lvl3_full_domain"),
    )
    parser.add_argument(
        "output_folder",
        nargs="?",
        type=Path,
        default=Path("plots/frames_lvl3_full_domain_cropped"),
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Replace the source frames instead of creating an output folder.",
    )
    args = parser.parse_args()

    count = crop_frames(args.input_folder, args.output_folder, args.in_place)
    destination = "the source folders" if args.in_place else f"'{args.output_folder}'"
    print(f"Cropped {count} frame(s) into {destination}.")


if __name__ == "__main__":
    main()
