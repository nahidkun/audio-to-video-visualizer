import moderngl
import numpy as np
from PIL import Image

from src.core.audio.loader import AudioLoader
from src.core.audio.fft_analyzer import FFTAnalyzer
from moviepy.editor import ImageSequenceClip, AudioFileClip

# ── GLSL Shaders ─────────────────────────────────────────────────────────────

VERT = """
#version 330
in vec2 in_vert;
void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

FRAG = """
#version 330

uniform vec2  u_resolution;
uniform float u_time;
uniform float u_bass;
uniform float u_mid;
uniform float u_high;

out vec4 fragColor;

void main() {
    vec2 st = gl_FragCoord.xy / u_resolution;
    
    float pct = 0.0;
    
    pct = abs(sin(distance(st, vec2(0.510,0.480)) * (u_time + 100.) * 42.384));

    vec3 color = smoothstep(0.716 - u_bass * 0.2, 0.168 - u_mid + 0.3, vec3(pct) + u_high);
    fragColor = vec4(color, 1.0);
}
"""

# ── Config ────────────────────────────────────────────────────────────────────

AUDIO_PATH = "music/cantstopme 153.mp3"   # ← change this to your audio file
WIDTH      = 1280
HEIGHT     = 720
FPS        = 60

# ── Audio setup ───────────────────────────────────────────────────────────────

print("Loading audio...")
loader   = AudioLoader(AUDIO_PATH)
analyzer = FFTAnalyzer(loader, num_bands=64, fps=FPS)

# total_frames = int(loader.duration * FPS)
total_frames = FPS * 20

info = loader.get_info()
print(f"Track duration : {info['duration']:.2f}s")
print(f"Total frames   : {total_frames}")

# ── ModernGL setup ────────────────────────────────────────────────────────────

ctx  = moderngl.create_standalone_context()
prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)

# Fullscreen quad — 4 corners covering -1 to 1
vertices = np.array([
    -1.0, -1.0,
     1.0, -1.0,
    -1.0,  1.0,
     1.0,  1.0,
], dtype='f4')

vbo = ctx.buffer(vertices.tobytes())
vao = ctx.simple_vertex_array(prog, vbo, 'in_vert')
fbo = ctx.simple_framebuffer((WIDTH, HEIGHT))
fbo.use()

# ── Render loop ───────────────────────────────────────────────────────────────

frames = []

print("Rendering...")

for frame_idx in range(total_frames):
    t = frame_idx / FPS

    # ── Pull audio features for this frame ──
    bass = analyzer.get_bass(frame_idx)
    mid  = analyzer.get_mid_frequencies(frame_idx)
    high = analyzer.get_high_frequencies(frame_idx)

    # ── Pushing values to shader ──
    prog['u_resolution'].value = (WIDTH, HEIGHT)
    prog['u_time'].value       = t
    prog['u_bass'].value       = float(bass)
    prog['u_mid'].value        = float(mid)
    prog['u_high'].value       = float(high)

    # ── Render ──
    ctx.clear(0.0, 0.0, 0.0)
    vao.render(moderngl.TRIANGLE_STRIP)

    # ── Read pixels back to NumPy ──
    raw   = fbo.read(components=3)
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
    frame = np.flipud(frame)  # flip — OpenGL origin is bottom-left
    frames.append(frame)

    # Progress log every second
    if frame_idx % FPS == 0:
        seconds_done = frame_idx // FPS
        print(f"  {seconds_done}s / {int(loader.duration)}s")

print("Render complete.")

# ── Save preview frame ────────────────────────────────────────────────────────

# Picks a frame from the middle of the track for a more interesting preview
mid_frame = frames[len(frames) // 2]
image = Image.fromarray(mid_frame).save("preview_frame.png")
print("Preview saved → preview_frame.png")

clip  = ImageSequenceClip(frames, fps=FPS)
audio = AudioFileClip(AUDIO_PATH)
clip  = clip.set_audio(audio)
clip.write_videofile("output.mp4", codec="libx264", audio_codec="aac")
print("Video saved → output.mp4")

# ── Next steps ────────────────────────────────────────────────────────────────

# 4. When ready for full FFT spectrum (all 64 bands as a texture):
#
#    spectrum_tex = ctx.texture((64, 1), 1, dtype='f4')
#    spectrum_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
#    spectrum_tex.use(location=0)
#    prog['u_spectrum'] = 0
#
#    # inside loop:
#    bands = analyzer.get_frequency_bands(frame_idx).astype('f4')
#    spectrum_tex.write(bands.tobytes())
#
#    # in GLSL:
#    # uniform sampler2D u_spectrum;
#    # float energy = texture(u_spectrum, vec2(freqBin, 0.0)).r;