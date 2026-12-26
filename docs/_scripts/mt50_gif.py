"""Record the scripted expert policies on all MT50 tasks as one GIF.

Usage, from the root of the repository::

    MUJOCO_GL=egl python docs/_scripts/mt50_gif.py docs/_static/mt50.gif

Each tile shows one episode. After the success, the last frame is kept.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from PIL import Image, ImageDraw

import metaworld
from metaworld.policies import ENV_POLICY_MAP

COLUMNS = 10
CAPTION_HEIGHT = 12


def record_episode(
    name: str, seed: int, size: int, stride: int, n_frames: int
) -> tuple[list[np.ndarray], bool]:
    """Record one episode of the expert policy. Returns the frames and the success."""
    benchmark = metaworld.MT1(name, seed=seed)
    render_size = 2 * size
    left, top = int(0.7 * size), int(0.55 * size)
    env = benchmark.train_classes[name](
        render_mode="rgb_array",
        camera_name="corner2",
        width=render_size,
        height=render_size,
    )
    env.set_task(benchmark.train_tasks[0])
    policy = ENV_POLICY_MAP[name]()

    def render() -> np.ndarray:
        # The camera is upside down. Rotate the image and keep the work area.
        image = np.rot90(env.render(), 2)
        return image[top : top + size, left : left + size].copy()

    obs, _ = env.reset()
    frames = [render()]
    success = False
    while len(frames) < n_frames and not success:
        for _ in range(stride):
            action = np.clip(policy.get_action(obs), -1, 1)
            obs, _, _, _, info = env.step(action)
            success = success or bool(info["success"])
        frames.append(render())
    env.close()
    frames += [frames[-1]] * (n_frames - len(frames))
    return frames, success


def add_caption(frame: np.ndarray, text: str) -> np.ndarray:
    """Add a line of text below a frame."""
    height, width, _ = frame.shape
    image = Image.new("RGB", (width, height + CAPTION_HEIGHT), "white")
    image.paste(Image.fromarray(frame))
    draw = ImageDraw.Draw(image)
    draw.text((width / 2, height), text, fill="black", anchor="ma", font_size=8)
    return np.asarray(image)


def main() -> None:
    """Record all tasks and write the GIF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="output file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=108, help="tile size in pixels")
    parser.add_argument("--stride", type=int, default=4, help="steps per frame")
    parser.add_argument("--frames", type=int, default=50, help="frames of the GIF")
    args = parser.parse_args()

    names = list(metaworld.MT50(seed=args.seed).train_classes)
    record = partial(
        record_episode,
        seed=args.seed,
        size=args.size,
        stride=args.stride,
        n_frames=args.frames,
    )
    tiles = []
    with ProcessPoolExecutor() as pool:
        for name, (frames, success) in zip(names, pool.map(record, names)):
            print(f"{name}: {'success' if success else 'no success'}")
            caption = name.removesuffix("-v3").replace("-", " ")
            tiles.append([add_caption(frame, caption) for frame in frames])

    grid = np.array(tiles)  # (tasks, frames, height, width, 3)
    rows = [
        np.concatenate(grid[i : i + COLUMNS], axis=2)
        for i in range(0, len(grid), COLUMNS)
    ]
    images = [Image.fromarray(frame) for frame in np.concatenate(rows, axis=1)]
    palette = images[0].quantize(64)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(
        args.path, save_all=True, append_images=images[1:], duration=100, loop=0
    )


if __name__ == "__main__":
    main()
