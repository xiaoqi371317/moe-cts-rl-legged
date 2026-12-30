"""Draw a Chinese, data-driven training summary for the comparison movie."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from mimicnow_style import bg, fog, font, gold, height, ink, soft, teal, width
from PIL import Image, ImageDraw


def duration(seconds):
    minute, second = divmod(round(seconds), 60)
    return f"{minute} 分 {second:02d} 秒"


def result_card(
    curve, validation, baseline, index, hardware, independent=True, *, verified=False, detail=False
):
    rows = curve["controllers"]
    base, best = validation["controllers"][0], validation["controllers"][index]
    if best is base or any(base.get(k) != rows[0].get(k) for k in ("checkpoint", "sha256", "iteration")):
        raise ValueError("Use the same first controller and a valid non-baseline index")
    stamp = next(e for e in baseline["checkpoints"] if e["iteration"] == base["iteration"])
    if stamp.get("sha256") and stamp["sha256"] != base["sha256"]:
        raise ValueError("The baseline clock refers to a different checkpoint")
    original = stamp["elapsed"]
    if "first_sustained" not in curve or not best["training_seconds"]:
        raise ValueError("Need chronological, timed snapshots and a timed comparison controller")
    if independent and set(curve["evaluation_seeds"]) & set(validation["evaluation_seeds"]):
        raise ValueError("Independent validation needs separate evaluation seeds")
    first = curve["first_sustained"]
    hybrid = any(r.get("phase") == "refine" for r in rows[1:])
    refined_best = best.get("phase") == "refine"
    zoom = detail and hybrid and (not first or first.get("phase") == "refine")
    if zoom:
        first_refine = next(i for i, r in enumerate(rows[1:], 1) if r.get("phase") == "refine")
        # Keep the transition into refinement. All decisions and timings
        # still come from the full curve, including the world-only points.
        rows = rows[:1] + rows[max(1, first_refine - 1) :]
    image = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(image, "RGBA")

    def text(x, y, label, size=25, col=ink, strong=False, anchor="lm"):
        d.text((x, y), label, font=font(size, strong), fill=col, anchor=anchor)

    text(65, 61, "0bug    /    训练用时对比", 32, ink, True)
    text(1855, 61, hardware + "    ·    Isaac Gym", 25, fog, anchor="rm")
    d.line((65, 111, 1855, 111), fill=soft, width=2)
    if first:
        elapsed = first["training_seconds"]
        text(65, 187, duration(elapsed), 64, teal, True)
        text(560, 191, "两项均值首次连续超过原版", 44, ink, True)
        text(1855, 183, f"{original / elapsed:.1f} ×", 62, teal, True, anchor="rm")
        text(1855, 250, "原版训练用时 ÷ 首次持续超过的用时", 22, fog, anchor="rm")
    else:
        text(65, 187, "本轮训练尚未持续超过原版", 56, ink, True)
    text(
        68,
        265,
        f"MoE-CTS 训练 {base['iteration']:,} 轮用时 {duration(original)}。两项指标连续 {curve['consecutive']} 个存档都更高时，取第一个存档的用时。",
        24,
        fog,
    )
    d.line((65, 320, 1855, 320), fill=soft, width=2)
    title = "校正阶段" if zoom else "训练过程"
    if verified:
        title += f"   /   {curve['paired_trials']:,} 组复测"
    text(67, 378, title, 26 if verified else 30, ink, True)
    training_label = "MimicNow + 校正" if hybrid else "MimicNow 存档"
    for x, color, label in [(439, gold, "原版最终成绩"), (752, teal, training_label)]:
        d.line((x, 380, x + 44, 380), fill=color, width=4)
        text(x + 60, 376, label, 23, color)
    times = np.array([row["training_seconds"] / 60 for row in rows[1:]])
    start_t = math.floor(times.min() * 10.0) * 0.1 if zoom else 0.0
    last = max(start_t + 0.5, math.ceil(times.max() * 2.0) * 0.5)
    start_x, end_x = 170, 1018

    def xpos(t):
        return start_x + (end_x - start_x) * (t - start_t) / (last - start_t)

    def chart(key, name, top, ticks):
        scores = np.array([entry[key]["mean"] for entry in rows])
        floor, ceiling = scores.min(), scores.max()
        margin = max(0.002, 0.13 * (ceiling - floor))
        low, high = floor - margin, ceiling + margin
        bottom = top + 160

        def y(v):
            return bottom - (v - low) / (high - low) * 160

        text(68, top - 35, name, 23, ink, True)
        for v in np.linspace(low, high, 4):
            d.line((start_x, y(v), end_x, y(v)), fill=(*soft, 184), width=1)
            text(start_x - 18, y(v), f"{v:.3f}", 18, fog, anchor="rm")
        for m in np.linspace(start_t, last, 6):
            xx = xpos(m)
            d.line((xx, top, xx, bottom), fill=(*soft, 145), width=1)
            if ticks:
                text(xx, bottom + 29, f"{m:.1f}", 19, fog, anchor="mm")
        for xx in range(start_x, end_x, 19):
            d.line((xx, y(scores[0]), xx + 12, y(scores[0])), fill=gold, width=3)
        points = list(zip(xpos(times).tolist(), y(scores[1:]).tolist()))
        if len(points) > 1:
            d.line(points, fill=teal, width=4, joint="curve")
        for xx, yy in points:
            d.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=teal)
        if first is not None:
            idx = next(i for i, row in enumerate(rows[1:]) if row["checkpoint"] == first["checkpoint"])
            xx, yy = points[idx]
            d.line((xx, top, xx, bottom), fill=(*ink, 163), width=2)
            d.ellipse((xx - 9, yy - 9, xx + 9, yy + 9), fill=teal, outline=bg, width=2)
            d.ellipse((xx - 11, yy - 11, xx + 11, yy + 11), outline=ink, width=2)

    chart("score", "跟踪分", 479, False)
    chart("reward_per_s", "原环境每秒奖励", 735, True)
    text(590, 962, "从进程启动到模型存档的用时（分钟）", 20, fog, anchor="mm")
    d.line((1106, 359, 1106, 954), fill=soft, width=2)
    text(1169, 378, "最佳模型独立复测" if independent else "模型对比", 30, ink, True)
    text(1854, 378, f"{validation['paired_trials']:,} 组配对试验", 22, fog, anchor="rm")
    text(1568, 466, "MoE-CTS", 24, gold, True, "rm")
    text(1850, 466, "MimicNow + 校正" if refined_best else "MimicNow 最佳", 24, teal, True, "rm")
    comparison = [
        ("训练用时", duration(original), duration(best["training_seconds"])),
        ("跟踪分", f"{base['score']['mean']:.4f}", f"{best['score']['mean']:.4f}"),
        ("每秒奖励", f"{base['reward_per_s']['mean']:.3f}", f"{best['reward_per_s']['mean']:.3f}"),
        ("全程成功率", f"{base['success']['mean']:.2%}", f"{best['success']['mean']:.2%}"),
        (
            "达标时间占比",
            f"{base['on_target_fraction']['mean']:.2%}",
            f"{best['on_target_fraction']['mean']:.2%}",
        ),
    ]
    for i, (label, a, b) in enumerate(comparison):
        y = 547 + 82 * i
        d.line((1168, y - 40, 1850, y - 40), fill=(*soft, 200), width=1)
        text(1168, y, label, 22, fog)
        text(1568, y, a, 23 if i == 0 else 28, ink, True, "rm")
        text(1850, y, b, 23 if i == 0 else 28, teal, True, "rm")
    text(1168, 947, "达标时间占比按速度、偏航、高度三项同时满足容差计算。", 20, fog)
    d.line((65, 990, 1855, 990), fill=soft, width=2)
    text(
        65,
        1032,
        "跟踪分取速度、偏航和高度三项均值，失败后记零。计时包含仿真初始化、世界模型训练、起步校准"
        + ("和 PhysX 策略校正。" if hybrid or refined_best else "。"),
        22,
        fog,
    )
    text(1855, 1032, "0bug    /    仿真评测", 22, fog, anchor="rm")
    return image


def training_paths(curve, old, baseline):
    """Two independent, matched evaluation panels on a common elapsed-time axis."""
    if any(curve[k] != old[k] for k in ("evaluation_seeds", "paired_trials", "protocol")):
        raise ValueError("Use the same evaluation conditions for both learning curves")
    if "first_sustained" not in curve:
        raise ValueError("Expected a chronologically complete policy sequence")
    if curve["controllers"][0]["sha256"] != old["controllers"][0]["sha256"]:
        raise ValueError("Compare both curves to the same baseline")
    stamps = {s["sha256"]: s for s in baseline["checkpoints"]}
    original = sorted(old["controllers"], key=lambda x: x["iteration"])
    for r in original:
        if r["sha256"] not in stamps or stamps[r["sha256"]]["iteration"] != r["iteration"]:
            raise ValueError("Original curve doesn't match the baseline clock")
    if original[-1]["sha256"] != old["controllers"][0]["sha256"]:
        raise ValueError("Use the last CTS policy as first reference")
    new = curve["controllers"][1:]
    ref = curve["controllers"][0]
    first = curve["first_sustained"]
    old_t = np.array([stamps[r["sha256"]]["elapsed"] for r in original]) / 60
    new_t = np.array([r["training_seconds"] for r in new]) / 60
    if not np.all(np.diff(old_t) > 0) or not np.all(np.diff(new_t) > 0):
        raise ValueError("Expected increasing training time")
    cut = max(0, next((i for i, r in enumerate(new) if r.get("phase") == "refine"), len(new) // 2) - 1)
    image = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(image, "RGBA")

    def text(x, y, label, size=23, col=ink, bold=False, anchor="lm"):
        d.text((x, y), label, font=font(size, bold), fill=col, anchor=anchor)

    text(65, 65, "0bug    /    同一测试下的学习曲线", 36, ink, True)
    text(1855, 65, f"{curve['paired_trials']:,} 组配对试验    ·    每组固定指令 5 秒", 24, fog, False, "rm")
    d.line((65, 117, 1855, 117), fill=soft, width=2)
    new_name = "MimicNow + 校正" if new[-1].get("phase") == "refine" else "MimicNow"
    for x, c, title in [(65, gold, "MoE-CTS"), (330, teal, new_name)]:
        d.line((x, 173, x + 55, 173), fill=c, width=5)
        text(x + 72, 171, title, 25, c, True)
    if first:
        text(
            1855,
            170,
            f"两项均值持续超过原版的首份存档    {duration(first['training_seconds'])}",
            27,
            ink,
            True,
            "rm",
        )
    text(65, 242, "全程   /   训练分钟数按对数刻度显示", 24, ink, True)
    text(1162, 242, "后段放大   /   虚线为原版最终成绩", 24, ink, True)

    def panel(metric, label, upper, detail):
        a, b = np.array([r[metric]["mean"] for r in original]), np.array([r[metric]["mean"] for r in new])
        target = ref[metric]["mean"]
        start, end = (1269, 1848) if detail else (167, 1030)
        bottom = upper + 226
        vals = np.r_[b[cut:], target] if detail else np.r_[a, b]
        margin = max((vals.max() - vals.min()) * 0.1, 0.003)
        low, high = vals.min() - margin, vals.max() + margin
        if detail:
            lo, hi = new_t[cut], new_t[-1]
            marks = np.linspace(lo, hi, 5)

            def x(u):
                return start + (u - lo) / max(hi - lo, 0.001) * (end - start)
        else:
            lo = min(0.5, new_t.min(), old_t.min())
            hi = max(225.0, new_t.max(), old_t.max())
            marks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if lo <= t <= hi]

            def x(u):
                return start + np.log(u / lo) / np.log(hi / lo) * (end - start)

        def y(v):
            return bottom - (v - low) / (high - low) * (bottom - upper)

        text(start - 92, upper - 23, label, 20, fog)
        for ordinate in np.linspace(low, high, 5):
            d.line((start, y(ordinate), end, y(ordinate)), fill=soft, width=1)
            text(start - 14, y(ordinate), f"{ordinate:.3f}", 18, fog, False, "rm")
        for t in marks:
            xx = x(t)
            d.line((xx, upper, xx, bottom), fill=(*soft, 120), width=1)
            text(xx, bottom + 22, f"{t:.1f}" if detail else f"{t:g}", 19, fog, False, "mm")

        def line(t, v, c):
            xy = list(zip(x(t).tolist(), y(v).tolist()))
            if len(xy) > 1:
                d.line(xy, fill=c, width=4, joint="curve")
            for xx, yy in xy:
                d.ellipse((xx - 5, yy - 5, xx + 5, yy + 5), fill=c)

        if detail:
            for xx in range(start, end, 20):
                d.line((xx, y(target), xx + 12, y(target)), fill=gold, width=3)
            line(new_t[cut:], b[cut:], teal)
        else:
            line(old_t, a, gold)
            line(new_t, b, teal)
        if first:
            k = next(i for i, r in enumerate(new) if r["checkpoint"] == first["checkpoint"])
            if not detail or k >= cut:
                xx, yy = x(new_t[k]), y(b[k])
                d.line((xx, upper, xx, bottom), fill=(*ink, 168), width=2)
                d.ellipse((xx - 10, yy - 10, xx + 10, yy + 10), outline=ink, width=3)

    for detail in (False, True):
        panel("score", "跟踪分", 307, detail)
        panel("reward_per_s", "原环境每秒奖励", 636, detail)
    d.line((1105, 225, 1105, 902), fill=soft, width=2)
    d.line((65, 928, 1855, 928), fill=soft, width=2)
    text(
        65,
        965,
        f"横轴为进程启动到存档的实际分钟数。原版 {original[-1]['iteration']:,} 轮用时 {duration(old_t[-1] * 60)}。每个圆点代表一份实际评测的存档。",
        22,
        fog,
    )
    text(
        65,
        1015,
        "使用相同的开发集种子分批测试。接触求解有随机性，右图采用同批次原版作为基准。连线用于阅读，未存档时刻的成绩未知。",
        22,
        fog,
    )
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("curve", type=Path, help="Output of compare_mimicnow.py for the training timeline")
    p.add_argument("validation", type=Path, help="Comparison of baseline and best policy")
    p.add_argument("baseline", type=Path, help="CTS checkpoint timings")
    p.add_argument("output", type=Path)
    p.add_argument("--index", type=int, default=-1)
    p.add_argument("--hardware", default="单卡 NVIDIA L20")
    p.add_argument("--same-seeds", action="store_true")
    p.add_argument(
        "--confirmation", type=Path, help="Use an independent complete curve for the closing card"
    )
    p.add_argument(
        "--detail",
        action="store_true",
        help="Zoom the card in on refinement while keeping full elapsed times",
    )
    p.add_argument("--originals", type=Path, help="Matched CTS timeline with the final weight first")
    p.add_argument("--paths-output", type=Path, help="Additional learning curve comparison PNG")
    args = p.parse_args()
    if bool(args.originals) != bool(args.paths_output):
        p.error("Use --originals and --paths-output together")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = [
        json.loads(path.read_text(encoding="utf-8")) for path in (args.curve, args.validation, args.baseline)
    ]
    curve = data[0]
    if args.confirmation:
        from report_mimicnow import confirm

        curve = json.loads(args.confirmation.read_text(encoding="utf-8"))
        confirm(data[0], curve, data[0]["evaluation_seeds"] + data[1]["evaluation_seeds"])
    result_card(
        curve,
        *data[1:],
        args.index,
        args.hardware,
        not args.same_seeds,
        verified=bool(args.confirmation),
        detail=args.detail,
    ).save(args.output)
    if args.originals:
        old = json.loads(args.originals.read_text(encoding="utf-8"))
        args.paths_output.parent.mkdir(parents=True, exist_ok=True)
        training_paths(data[0], old, data[2]).save(args.paths_output)


if __name__ == "__main__":
    main()
