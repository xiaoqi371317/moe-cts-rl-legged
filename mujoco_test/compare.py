"""Record paired MuJoCo runs with actual simulated poses and telemetry."""

import csv
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw, ImageFont

from run import ROOT, Robot, demo, mj, np


@lru_cache(None)
def font(n):
    for path in [
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]:
        if Path(path).exists():
            return ImageFont.truetype(path, n)
    raise RuntimeError("Install a Chinese font to render the video.")


def record():
    left = Robot("original")
    right = Robot("best")
    # Reuse the same physics model for the two independent states.
    right.m = left.m
    right.d = mj.MjData(right.m)
    right.reset()
    bots = [left, right]
    colors = ["#ffb65e", "#45e3c3"]
    out = ROOT / "comparison.mp4"
    args = [
        ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1600x900",
        "-r",
        "25",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth = 65
    cam.elevation = -15
    cam.distance = 1.58
    with (
        mj.Renderer(left.m, 480, 800) as renderer,
        subprocess.Popen(args, stdin=subprocess.PIPE) as encoder,
        (ROOT / "comparison.csv").open("w", newline="") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            ["test", "seconds", "cmd_v", "cmd_yaw", "cmd_h"]
            + [
                side + "_" + k
                for side in ("original", "best")
                for k in ("v", "yaw", "h", "upright")
            ]
        )
        for idx, length in enumerate((1200, 400)):
            for b in bots:
                b.reset()
            traces = []
            travel = np.zeros(2)
            for i in range(length):
                cmd = demo(i / 100) if idx == 0 else (0.6 if i >= 100 else 0, 0, 0.16)
                states = [b.step(cmd) for b in bots]
                travel += np.abs([s[0] for s in states]) * 0.01
                writer.writerow([idx + 1, (i + 1) / 100, *cmd, *states[0], *states[1]])
                traces.append([cmd, *states])
                if i % 4 != 3:
                    continue
                image = Image.new("RGB", (1600, 900), "#0d1928")
                draw = ImageDraw.Draw(image)

                def label(x, y, s, n=24, color="white", draw=draw):
                    draw.text((x, y), s, font=font(n), fill=color)

                label(32, 16, "0bug   /   MuJoCo 平地闭环对比", 31)
                label(
                    940,
                    22,
                    (
                        "01   变速、转向、调高与倒车"
                        if idx == 0
                        else "02   复位后以 0.6 m/s 起步"
                    ),
                )
                label(1430, 22, f"{(i + 1) / 100:5.2f} s")
                for j, bot in enumerate(bots):
                    cam.lookat[:] = bot.d.qpos[:3]
                    cam.lookat[2] += 0.09
                    renderer.update_scene(bot.d, camera=cam)
                    x = 800 * j
                    image.paste(Image.fromarray(renderer.render()), (x, 76))
                    draw.rounded_rectangle(
                        (x + 20, 93, x + 630, 150), radius=9, fill="#142337"
                    )
                    label(
                        x + 37,
                        104,
                        [
                            "MoE-CTS    /    15,000 轮    /    208 分 56 秒",
                            "MimicNow + 配对校正    /    8,600 轮    /    26 分 11 秒",
                        ][j],
                        24,
                        colors[j],
                    )
                    label(x + 29, 500, f"纵向累计路程   {travel[j]:.2f} m", 23)
                draw.line((800, 76, 800, 556), fill="#0d1928", width=4)
                label(32, 575, "指令", 24)
                label(145, 575, "原版", 24, colors[0])
                label(260, 575, "新版", 24, colors[1])
                label(
                    880,
                    576,
                    "100 Hz 控制    /    25 fps 原速    /    同一模型、初态与指令",
                    22,
                    "#b7c9dc",
                )
                for k, (title, lo, hi) in enumerate(
                    [
                        ("速度  m/s", -1.3, 1.4),
                        ("转向  rad/s", -1.2, 1.6),
                        ("高度  cm", 8, 22),
                    ]
                ):
                    x = 34 + k * 526
                    label(x, 631, title)
                    for r in range(4):
                        draw.line(
                            (x, 694 + 54 * r, x + 465, 694 + 54 * r), fill="#35465b"
                        )
                    for c, col in enumerate(["white", *colors]):
                        vals = [t[c][k] * (100 if k == 2 else 1) for t in traces]
                        label(x + 184 + 99 * c, 633, f"{vals[-1]:.2f}", 23, col)
                        pts = [
                            (
                                x + 465 * q / length,
                                856 - 162 * min(1, max(0, (v - lo) / (hi - lo))),
                            )
                            for q, v in enumerate(vals)
                        ]
                        draw.line(pts, fill=col, width=3)
                        xx, yy = pts[-1]
                        draw.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=col)
                if i == 319 and not idx:
                    image.save(ROOT / "preview.png")
                encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")
    print(out)


if __name__ == "__main__":
    record()
