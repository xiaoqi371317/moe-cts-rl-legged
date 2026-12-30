"""Shared type and colour settings for the 1080p evaluation movie and plot."""

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont


@lru_cache(None)
def font(size, bold=False):
    paths = [
        "C:/Windows/Fonts/msyh" + ("bd" if bold else "") + ".ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise RuntimeError("Install a Chinese font, such as Microsoft YaHei or Noto Sans CJK.")


bg = (14, 25, 41)
ink = (244, 247, 252)
fog = (172, 190, 209)
teal = (54, 223, 194)
gold = (255, 175, 76)
soft = (59, 76, 95)
white = (255, 255, 255)
width, height = 1920, 1080
