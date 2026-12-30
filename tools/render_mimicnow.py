"""Offline viewer for 0bug Isaac Gym rigid-body poses. No kinematic retargeting."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import glfw
import imageio.v2 as imageio
import numpy as np
from mimicnow_style import bg, fog, font, gold, height, ink, soft, teal, white, width
from OpenGL import GL
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image, ImageDraw
from report_mimicnow import running_score
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
MESH = ROOT / "assets/0bug/meshes"
W, H = 1440, 810
M = 2048
VS = """#version 330 core
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
uniform mat4 obj,cam,light;
out vec3 pos,norm;
out vec4 shadow;
void main(){
    vec4 point=obj*vec4(p,1.);
    gl_Position=cam*point;
    pos=point.xyz;
    norm=mat3(obj)*n;
    shadow=light*point;
}"""
FS = """#version 330 core
in vec3 pos,norm;
in vec4 shadow;
out vec4 color;
uniform vec3 eye,tint,origin;
uniform int floorPlane;
uniform sampler2DShadow depth;
float edge(vec2 q){
    vec2 wid=fwidth(q);
    vec2 a=abs(fract(q+.5)-.5)/max(wid,vec2(.0001));
    return 1.-min(min(a.x,a.y),1.);
}
void main(){
    vec3 N=normalize(norm);
    vec3 V=normalize(eye-pos);
    vec3 L=normalize(vec3(-1.15,-1.2,2.35));
    vec3 sp=shadow.xyz*.5+.5;
    float v=0.;
    for(int i=-2;i<=2;i++)for(int j=-2;j<=2;j++)
       v+=texture(depth,vec3(sp.xy+vec2(i,j)*.00068,sp.z-.00065));
    float shade=.42+.58*v/25.;
    vec3 surface;
    if(floorPlane==1){
        vec2 project=abs(N.z)>.4 ? pos.xy : (abs(N.x)>abs(N.y)?pos.yz:pos.xz);
        float grid=edge(project*4.)*.12+edge(project)*.26;
        float r=length(pos.xy-origin.xy);
        float falloff=.58+.40*exp(-.16*r*r);
        float occl=1.-.33*exp(-10.*r*r);
        float lightface=.54+.32*max(N.z,0.)+.25*max(dot(N,L),0.);
        float grade=smoothstep(.19,.48,length(N.xy));
        vec3 ground=mix(vec3(.68,.718,.742),vec3(.30,.418,.50),.85*grade);
        float line=1.-smoothstep(.005,.009,abs(abs(pos.y)-.55));
        float dash=1.-smoothstep(.136,.145,abs(fract(pos.x*2.)-.5));
        ground=mix(ground,vec3(.095,.26,.365),line*dash*.78);
        surface=(ground-grid)*falloff*occl*shade*lightface;
    }else{
        if(dot(N,V)<0.)N=-N;
        float f=max(dot(N,L),0.)*shade;
        float ambient=.30+.16*N.z;
        float rim=pow(max(0.,1.-dot(V,N)),3.);
        float spec=pow(max(0.,dot(normalize(L+V),N)),46.);
        vec3 R=reflect(-V,N);
        float softbox=pow(max(0.,dot(R,normalize(vec3(.38,-.68,.83)))),11.);
        float edge=pow(max(0.,dot(R,normalize(vec3(-.4,.56,.3)))),18.);
        float bounced=.22*max(0.,dot(N,normalize(vec3(.7,.98,.62))));
        surface=tint*(ambient+f*.86+bounced)+vec3(.89,.94,1.)*
            (.14*rim+.46*shade*spec+.15*softbox+.12*edge);
        surface*=.63+.37*min(max(pos.z-origin.z+.16,0.)*8.,1.);
    }
    color=vec4(pow(max(surface,vec3(0.)),vec3(1./2.2)),1.);
}"""
DEPTH = """#version 330 core
void main(){}"""


def look(pos, t):
    z = pos - t
    z = z / np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, y, z])
    m[:3, 3] = -m[:3, :3] @ pos
    return m


def perspective():
    f = 1 / np.tan(np.deg2rad(15.0))
    return np.array([[f * H / W, 0, 0, 0], [0, f, 0, 0], [0, 0, -1.005, -0.101], [0, 0, -1.0, 0]])


def makebuf(name):
    if isinstance(name, np.ndarray):
        # Same (a, c, b) and (a, d, c) diagonals as the original trimesh.
        a, b, c, d = name[:-1, :-1], name[:-1, 1:], name[1:, 1:], name[1:, :-1]
        triangles = np.stack((a, c, b, a, d, c), axis=2).reshape(-1, 3, 3)
        n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        area = np.linalg.norm(n, axis=1)
        keep = area > 1e-9
        normals = (n[keep] / area[keep, None])[:, None, :]
        x = (
            np.concatenate((triangles[keep], np.broadcast_to(normals, triangles[keep].shape)), axis=2)
            .reshape(-1, 6)
            .astype(np.float32)
        )
    elif name is not None:
        a = np.fromfile(MESH / (name + ".STL"), dtype=[("n", "3f"), ("v", "(3,3)f"), ("a", "u2")], offset=84)
        x = np.empty((len(a), 3, 6), np.float32)
        x[:, :, :3] = a["v"]
        x[:, :, 3:] = a["n"][:, None]
        if np.abs(a["n"]).mean() < 0.01:
            v = x[:, :, :3]
            n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            x[:, :, 3:] = n[:, None, :] / np.maximum(np.linalg.norm(n, axis=1)[:, None, None], 1e-12)
        x = x.reshape(-1, 6)
    else:
        x = np.array(
            [
                (-40, -40, 0, 0, 0, 1),
                (40, -40, 0, 0, 0, 1),
                (40, 40, 0, 0, 0, 1),
                (-40, -40, 0, 0, 0, 1),
                (40, 40, 0, 0, 0, 1),
                (-40, 40, 0, 0, 0, 1),
            ],
            np.float32,
        )
    vao = GL.glGenVertexArrays(1)
    GL.glBindVertexArray(vao)
    vbo = GL.glGenBuffers(1)
    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
    GL.glBufferData(GL.GL_ARRAY_BUFFER, x.nbytes, x, GL.GL_STATIC_DRAW)
    for i in [0, 1]:
        GL.glVertexAttribPointer(i, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(i * 12))
        GL.glEnableVertexAttribArray(i)
    return vao, len(x)


def mat(prog, name, m):
    GL.glUniformMatrix4fv(
        GL.glGetUniformLocation(prog, name), 1, True, np.ascontiguousarray(m, dtype=np.float32)
    )


def vec(prog, name, c):
    GL.glUniform3f(GL.glGetUniformLocation(prog, name), *c)


class Viewer:
    def __init__(self, names):
        assert glfw.init()
        glfw.window_hint(glfw.VISIBLE, False)
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(W, H, "0bug Isaac Gym", None, None)
        glfw.make_context_current(self.win)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_MULTISAMPLE)
        GL.glClearColor(0.65, 0.71, 0.75, 1.0)
        self.prog = compileProgram(
            compileShader(VS, GL.GL_VERTEX_SHADER), compileShader(FS, GL.GL_FRAGMENT_SHADER)
        )
        self.shadow = compileProgram(
            compileShader(VS, GL.GL_VERTEX_SHADER), compileShader(DEPTH, GL.GL_FRAGMENT_SHADER)
        )
        self.plane = makebuf(None)
        self.meshes = [makebuf(n) for n in names]
        self.colors = [
            (0.109, 0.161, 0.238)
            if n == "base_link"
            else (0.036, 0.047, 0.062)
            if "wheel" in n
            else (0.96, 0.28, 0.045)
            if "1" in n
            else (0.72, 0.79, 0.84)
            for n in names
        ]
        self.fbo = GL.glGenFramebuffers(1)
        self.tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT32F, M, M, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None
        )
        for k, v in [
            (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_BORDER),
            (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_BORDER),
            (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR),
            (GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR),
            (GL.GL_TEXTURE_COMPARE_MODE, GL.GL_COMPARE_REF_TO_TEXTURE),
            (GL.GL_TEXTURE_COMPARE_FUNC, GL.GL_LEQUAL),
        ]:
            GL.glTexParameteri(GL.GL_TEXTURE_2D, k, v)
        GL.glTexParameterfv(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_BORDER_COLOR, [1.0, 1.0, 1.0, 1.0])
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self.tex, 0)
        GL.glDrawBuffer(GL.GL_NONE)
        GL.glReadBuffer(GL.GL_NONE)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def draw(self, poses, center, scene):
        center = center.copy()
        # center follows the measured local ground height.
        eye = center + np.array([0.9 if scene in (0, 3) else -0.9, -1.82, 0.84])
        cam = perspective() @ look(eye, center)
        light = np.diag([1.0, 1.0, -0.28, 1.0]) @ look(center + np.array([-1.15, -1.2, 2.35]), center)
        light[2, 3] -= 0.80
        models = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
        models[:, :3, 3] = poses[:, :3]
        models[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
        for prog, shadow in ((self.shadow, True), (self.prog, False)):
            GL.glUseProgram(prog)
            if shadow:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
                GL.glViewport(0, 0, M, M)
            else:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                GL.glViewport(0, 0, W, H)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            mat(prog, "cam", light if shadow else cam)
            if not shadow:
                mat(prog, "light", light)
                vec(prog, "eye", eye)
                vec(prog, "origin", poses[0, :3])
                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
                GL.glUniform1i(GL.glGetUniformLocation(prog, "depth"), 0)
                GL.glUniform1i(GL.glGetUniformLocation(prog, "floorPlane"), 1)
                mat(prog, "obj", np.eye(4))
                GL.glBindVertexArray(self.plane[0])
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, self.plane[1])
                GL.glUniform1i(GL.glGetUniformLocation(prog, "floorPlane"), 0)
            for i, (vao, count) in enumerate(self.meshes):
                mat(prog, "obj", models[i])
                if not shadow:
                    vec(prog, "tint", self.colors[i])
                GL.glBindVertexArray(vao)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, count)
        pixels = GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        return Image.fromarray(np.frombuffer(pixels, dtype=np.uint8).reshape(H, W, 3)[::-1])


def overview(scene, pts, data, meta, dt):
    """Flat scene uses a plan view. Other scenes show the terrain centreline."""
    xy = pts[:, :, 0, :2]
    if scene == 0:
        v, yaw = data["samples_0"][0, :, :2].T
        angle = (np.cumsum(yaw) - 0.5 * yaw) * dt
        steps = dt * v[:, None] * np.stack((np.cos(angle), np.sin(angle)), axis=1)
        goal = np.cumsum(steps, axis=0) + np.array([meta["x0"], 0.0])
        paths = np.concatenate((goal[None], xy), axis=0)
        lower, upper = paths.min((0, 1)), paths.max((0, 1))
        center = 0.5 * (lower + upper)
        scale = min(178.0 / max(1.0, upper[0] - lower[0]), 86.0 / max(0.2, upper[1] - lower[1]))
        return (paths - center) * [scale, -scale] + [108, 91]
    mesh = data[f"mesh_{scene}"]
    q = mesh[:, mesh.shape[1] // 2]
    keep = (q[:, 0] >= -3.75) & (q[:, 0] <= 1.2)
    pos, elev = q[keep, 0], q[keep, 2]
    scale = 72.0 / max(elev.max() - elev.min(), 0.17)
    profile = 132.0 - (elev - elev.min()) * scale

    def project(x):
        return np.stack((17.0 + (np.clip(x, -3.75, 1.2) + 3.75) * 37.0, np.interp(x, pos, profile)), axis=-1)

    return project(pos), project(xy[:, :, 0])


def draw_inset(d, overview, k, scene, side, offset):
    origin = np.array([offset + 720, 523])
    x, y = origin.tolist()
    col = [gold, teal][side]
    d.rounded_rectangle((x, y, x + 216, y + 150), radius=10, fill=(*bg, 214))
    if scene == 0:
        d.text((x + 16, y + 19), "俯视轨迹", font=font(17, True), fill=white, anchor="lm")
        d.text((x + 200, y + 19), "白线为指令", font=font(15), fill=fog, anchor="rm")
        goal = overview[0] + origin
        path = overview[side + 1, : k + 1] + origin
        d.line([tuple(a) for a in goal], fill=(*white, 152), width=2)
        if k:
            d.line([tuple(a) for a in path], fill=col, width=3)
        x0, y0 = path[-1]
    else:
        d.text((x + 16, y + 20), "地形剖面", font=font(17, True), fill=white, anchor="lm")
        d.text((x + 200, y + 20), "高度放大", font=font(15), fill=fog, anchor="rm")
        contour = [tuple(a) for a in overview[0] + origin]
        d.polygon([*contour, (contour[-1][0], y + 138), (contour[0][0], y + 138)], fill=(*fog, 68))
        d.line(contour, fill=ink, width=2)
        x0, y0 = overview[1][side, k] + origin
        d.line((x0, y + 45, x0, y0), fill=col, width=2)
    d.ellipse((x0 - 5, y0 - 5, x0 + 5, y0 + 5), fill=col, outline=bg, width=1)


def render(k, viewer, pts, stats, track, scene, duration, heading, left_label, right_label, inset, score):
    out = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(out, "RGBA")

    def text(x, y, v, size, col=ink, bold=False, anchor="lm"):
        d.text((x, y), str(v), font=font(size, bold), fill=col, anchor=anchor)

    text(44, 45, "0bug    /    轮腿机器人指令跟踪", 32, bold=True)
    text(1000, 45, heading, 28, ink, True, anchor="mm")
    text(1872, 45, f"{(k + 1) / 100:.2f}   /   {duration:.2f} s", 25, fog, anchor="rm")
    d.rectangle((0, 90, 1920, 95), fill=soft)
    d.rectangle((0, 90, 1920 * (k + 1) / len(pts[0]), 95), fill=teal)
    for i in range(2):
        tile = viewer.draw(pts[i, k], track[i, k], scene)
        tile = tile.crop((72, 0, W - 72, H)).resize((958, 600), Image.Resampling.LANCZOS)
        x = i * 962
        out.paste(tile, (x, 96))
        label = left_label if i == 0 else right_label
        size = 25
        while size > 12 and font(size, True).getlength(label) > 576:
            size -= 1
        if font(size, True).getlength(label) > 576:
            raise ValueError("Shorten the policy label for the video")
        d.rounded_rectangle(
            [
                x + 26,
                120,
                x + 26 + font(size, True).getlength(label) + 64,
                178,
            ],
            radius=8,
            fill=(*bg, 241),
        )
        d.ellipse((x + 42, 142, x + 56, 156), fill=[gold, teal][i])
        text(x + 70, 147, label, size, white, True)
        d.rounded_rectangle((x + 692, 120, x + 933, 178), radius=8, fill=(*bg, 226))
        text(x + 710, 147, "本段跟踪均分", 19, ink)
        text(x + 916, 146, f"{score[i]:.3f}", 26, [gold, teal][i], True, anchor="rm")
        draw_inset(d, inset, k, scene, i, x)
    text(46, 740, "实时状态", 26, white, True)
    for j, (label, col) in enumerate([("指令", ink), ("MoE-CTS", gold), ("MimicNow", teal)]):
        off = [244, 428, 650][j]
        d.line((off, 741, off + 41, 741), fill=col, width=5)
        text(off + 54, 740, label, 23, col)
    text(
        1870,
        740,
        "Isaac Gym   ·   100 Hz 采样   ·   25 fps 原速回放   ·   曲线平滑 σ = 40 ms",
        20,
        fog,
        anchor="rm",
    )
    for j, (name, unit, lo, hi, fmt) in enumerate(
        [
            ("纵向速度", "m/s", -1.2, 1.35, "+.2f"),
            ("偏航角速度", "rad/s", -1.3, 1.55, "+.2f")
            if scene == 0
            else ("前进位移", "m", -0.25, 4.1, ".2f"),
            ("车身高度", "cm", 3.0, 24.0, ".1f"),
        ]
    ):
        left = 52 + 636 * j
        start, end = left + 48, left + 536
        top, bottom = 851, 1019
        text(left, 813, name, 24, ink, True)
        text(left + 156, 816, unit, 18, fog)
        tracks = [stats[0, :, j], stats[0, :, j + 3], stats[1, :, j + 3]]
        lo = min(lo, float(np.min(tracks)) - 0.05)
        hi = max(hi, float(np.max(tracks)) + 0.05)

        def y(q, lo=lo, hi=hi, bottom=bottom, top=top):
            return bottom - (np.clip(q, lo, hi) - lo) / (hi - lo) * (bottom - top)

        step = 5 if j == 2 else max(1, int((hi - lo) / 3.4))
        ticks = range(int(np.ceil(lo / step)) * step, int(np.floor(hi / step)) * step + 1, step)
        for tick in ticks:
            yy = y(tick)
            d.line((start, yy, end, yy), fill=soft, width=1)
            text(start - 12, yy, tick, 17, fog, anchor="rm")
        for sec in [0, 3, 6, 9] if scene == 0 else [0, 2, 4, 5.6]:
            xx = start + (end - start) * sec / duration
            d.line((xx, top, xx, bottom), fill=(*soft, 110), width=1)
            text(xx, bottom + 18, f"{sec} s", 17, fog, anchor="mm")
        for i, (a, col) in enumerate(zip(tracks, [ink, gold, teal])):
            value = 0.0 if abs(a[k]) < (0.05 if j == 2 else 0.005) else a[k]
            text(left + 330 + 103 * i, 812, format(value, fmt), 24, col, True, anchor="rm")
            upto = k + 1
            xx = np.arange(upto) * ((end - start) / len(a)) + start
            pts_line = list(zip(xx.tolist(), y(a[:upto]).tolist()))
            if upto > 1:
                d.line(pts_line, fill=col, width=(2 if i == 0 else 4), joint="curve")
            x0, y0 = pts_line[-1]
            d.ellipse((x0 - 5, y0 - 5, x0 + 5, y0 + 5), fill=col)
    return out


TITLES = ("平地变指令", "上坡", "粗糙坡面", "下台阶", "上台阶")


def scene_frames(data, info, i, viewer, args):
    meta = info["scenes"][i]
    pts = data[f"poses_{i}"]
    raw = data[f"samples_{i}"]
    if not (np.array_equal(raw[0, :, :3], raw[1, :, :3]) and (raw[:, :, 9] == 0.0).all()):
        raise ValueError("The comparison requires identical commands and uninterrupted trajectories")
    if np.array_equal(pts[0], pts[1]) or not (np.isfinite(pts).all() and np.isfinite(raw).all()):
        raise ValueError("Invalid pose data")
    # Only smooth the camera and telemetry. Every drawn link is the actual
    # rigid transform at that simulation tick, without pose interpolation.
    viewer.plane = makebuf(data[f"mesh_{i}"])
    track = gaussian_filter1d(pts[:, :, 0, :3], 14.0, axis=1)
    track[:, :, 2] = 0.225 + gaussian_filter1d(pts[:, :, 0, 2] - raw[:, :, 5], 18.0, axis=1)
    stats = raw.copy()
    stats[:, :, 3:6] = gaussian_filter1d(raw[:, :, 3:6], 4.0, axis=1)
    stats[:, :, [2, 5]] *= 100.0
    if i > 0:
        stats[:, :, 1] = np.cumsum(raw[:, :, 0], axis=1) * info["dt"]
        stats[:, :, 4] = gaussian_filter1d(pts[:, :, 0, 0] - meta["x0"], 4.0, axis=1)
    label = "高速测试   ·   " if info.get("stress") else ""
    level = f"   ·   难度 {meta['level']}" if i else ""
    title = f"{i + 1:02d}   /   05      {label}{TITLES[i]}{level}"
    inset = overview(i, pts, data, meta, info["dt"])
    score = running_score(raw)
    indices = range(3, len(pts[0]), 4) if args.output.suffix == ".mp4" else [args.tick]
    for k in indices:
        yield render(
            k,
            viewer,
            pts,
            stats,
            track,
            i,
            len(pts[0]) * info["dt"],
            title,
            args.left,
            args.right,
            inset,
            score[:, k],
        )


def check_video(args, reference):
    """Decode the actual H.264 file and compare a 12 px sample grid on every frame."""
    errors = []
    with imageio.get_reader(str(args.output), format="ffmpeg") as reader:
        meta = reader.get_meta_data()
        if abs(meta["fps"] - 25) > 1e-4 or tuple(meta["size"]) != (width, height) or meta["codec"] != "h264":
            raise ValueError("Expected full HD H.264 at 25 fps")
        for i, frame in enumerate(reader):
            if i >= len(reference) or frame.shape != (height, width, 3):
                raise ValueError("Unexpected number or size of video frames")
            actual = frame[6::12, 6::12].astype(np.float32)
            errors.append(float(np.abs(actual - reference[i]).mean()))
    if not errors or len(errors) != len(reference) or max(errors) > 8.0:
        raise ValueError(f"Frame count or encoding mismatch ({len(errors)} of {len(reference)} frames)")
    files = [args.input, args.output]
    if args.closing_card:
        files.append(args.closing_card)
    result = {
        "codec": meta["codec"],
        "fps": meta["fps"],
        "size": list(meta["size"]),
        "frames": len(errors),
        "grid_pixels_per_frame": int(reference[0].size // 3),
        "mean_rgb_mae": float(np.mean(errors)),
        "max_frame_rgb_mae": max(errors),
        "labels": [args.left, args.right],
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
    }
    sidecar = args.output.with_suffix(".checks.json")
    sidecar.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Checked {len(errors)} frames, worst mean RGB error {max(errors):.2f}/255. Saved {sidecar}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Archive from scripts.record_mimicnow")
    p.add_argument("output", type=Path, help="An MP4 movie or a PNG preview")
    p.add_argument("--left", default="MoE-CTS")
    p.add_argument("--right", default="MimicNow")
    p.add_argument("--scene", type=int, choices=range(5))
    p.add_argument("--tick", type=int, default=240)
    p.add_argument("--closing-card", type=Path, help="Optional 1920x1080 RGB evaluation chart")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Decode the saved MP4 and check every frame against the rendered RGB grid",
    )
    args = p.parse_args()
    if args.verify and args.output.suffix != ".mp4":
        p.error("--verify is for MP4 output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.input, allow_pickle=False) as data:
        info = json.loads(data["info"].item())
        if abs(info["dt"] - 0.01) > 1e-7 or info["policies"][0] == info["policies"][1]:
            raise ValueError("Expected two distinct 100 Hz policies")
        viewer = Viewer(data["names"])
        try:
            if args.output.suffix == ".png":
                next(scene_frames(data, info, args.scene or 0, viewer, args)).save(args.output)
            elif args.output.suffix == ".mp4":
                samples = []
                with imageio.get_writer(
                    str(args.output),
                    fps=25,
                    codec="libx264",
                    quality=None,
                    macro_block_size=2,
                    ffmpeg_params=["-movflags", "+faststart", "-crf", "17"],
                ) as writer:

                    def append(image):
                        if args.verify:
                            samples.append(image[6::12, 6::12].copy())
                        writer.append_data(image)

                    for i in range(5) if args.scene is None else [args.scene]:
                        print(TITLES[i], flush=True)
                        for frame in scene_frames(data, info, i, viewer, args):
                            append(np.asarray(frame))
                    if args.closing_card:
                        chart = imageio.imread(args.closing_card)
                        if chart.shape != (height, width, 3):
                            raise ValueError("Expected a 1920x1080 RGB closing card")
                        for _ in range(25 * 6):
                            append(chart)
                if args.verify:
                    check_video(args, samples)
            else:
                p.error("Output must have .mp4 or .png suffix")
        finally:
            glfw.destroy_window(viewer.win)
            glfw.terminate()


if __name__ == "__main__":
    main()
