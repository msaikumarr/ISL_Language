"""
Web app: upload or record a video of Indian Sign Language signs and get an
English sentence.

video -> MediaPipe landmarks -> split into signs at the rests -> word classifier
-> language model -> sentence

Usage:
    python app.py --share              # in Colab: prints a public gradio.live link
    python app.py --backend claude     # Claude for the sentences (needs ANTHROPIC_API_KEY)
"""

import os
import sys
import json
import shutil
import argparse
import subprocess
import tempfile
import threading
import time
import math
from html import escape
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr

from data.include_dataset import include_dirs
from recognizer import SignRecognizer
from sentence_builder import SentenceBuilder
import emotion_recognizer
from fusion import fuse_text, assign_sign_emotions, overall_emotion

THEME_KW = dict(primary_hue="blue", secondary_hue="slate", neutral_hue="slate", radius_size="md",
                font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

CSS = """
:root {--ink: #0c1a3d; --accent: #2563eb; --accent-dark: #1e40af; --muted: #5b6b8c; --line: #cfe0fb;
       --surface: #ffffff; --surface-2: #eff5ff; --ok: #15803d; --warn: #b45309; --bad: #b91c1c;}
.dark {--ink: #e8f0ff; --accent: #60a5fa; --accent-dark: #93c5fd; --muted: #93a8cf; --line: #24407a;
       --surface: #0b1b3a; --surface-2: #112a57; --ok: #4ade80; --warn: #fbbf24; --bad: #f87171;}
.gradio-container {max-width: 100% !important; width: 100% !important; margin: 0 !important; padding: 20px 4vw !important; background: linear-gradient(180deg, #eaf2ff 0%, #f6faff 320px) !important;}
.dark .gradio-container {background: #07142e !important;}
.gradio-container main, .gradio-container .main, .gradio-container .fillable {max-width: 100% !important; width: 100% !important;}
footer {display: none !important;}

.hero {padding: 28px 32px; border-radius: 14px; color: #fff; background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 55%, #0ea5e9 100%);
       box-shadow: 0 14px 30px -18px rgba(37,99,235,.7); margin-bottom: 16px;}
.hero h1 {margin: 0 0 4px; font-size: 1.55rem; font-weight: 700; letter-spacing: -.01em; color: #fff;}
.hero p {margin: 0; font-size: .95rem; color: #dbeafe;}
.hero .pills {margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap;}
.hero .pill {border: 1px solid rgba(255,255,255,.35); padding: 3px 11px; border-radius: 6px; font-size: .78rem;
             color: #fff; background: rgba(255,255,255,.16);}

.card {border: 1px solid var(--line); border-radius: 14px; padding: 18px; background: var(--surface); box-shadow: 0 8px 24px -16px rgba(37,99,235,.35);}
.translate-btn {font-weight: 600 !important; border-radius: 10px !important; padding: 12px !important; background: linear-gradient(120deg, #1d4ed8, #2563eb 60%, #0ea5e9) !important; border: none !important; color: #fff !important; box-shadow: 0 10px 22px -10px rgba(37,99,235,.8) !important;}

.res-empty {text-align: center; padding: 64px 20px; color: var(--muted);}
.res-empty .t {display: block; color: var(--ink); font-size: 1.05rem; font-weight: 600; margin-bottom: 4px;}
.res-sentence {border: 1px solid var(--line); border-left: 5px solid var(--accent); border-radius: 12px;
               padding: 18px 22px; margin-bottom: 18px; background: var(--surface-2);}
.res-sentence .label {font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); font-weight: 600;}
.res-sentence .text {font-size: 1.65rem; font-weight: 600; line-height: 1.3; margin: 6px 0 14px; color: var(--ink);}
.res-actions button {background: var(--surface); color: var(--ink); border: 1px solid var(--line);
                     padding: 5px 14px; border-radius: 6px; cursor: pointer; margin-right: 8px; font-size: .85rem; font-weight: 500;}
.res-actions button:hover {border-color: var(--accent); color: var(--accent);}

.sec-title {font-weight: 600; margin: 2px 0 10px; font-size: .78rem; color: var(--muted);
            text-transform: uppercase; letter-spacing: .08em;}
.sign-row {display: grid; grid-template-columns: 30px 1fr 140px; gap: 12px; align-items: center;
           padding: 10px 4px; border-bottom: 1px solid var(--line);}
.sign-row .n {color: var(--muted); font-size: .8rem; font-variant-numeric: tabular-nums;}
.sign-row .w {font-weight: 600; font-size: 1rem; color: var(--ink);}
.sign-row .sub {font-size: .76rem; color: var(--muted);}
.bar {height: 6px; border-radius: 99px; background: var(--line); overflow: hidden;}
.bar > span {display: block; height: 100%; border-radius: 99px;}
.pct {font-size: .76rem; text-align: right; margin-top: 3px; font-weight: 600; font-variant-numeric: tabular-nums;}

.emo-card {border: 1px solid var(--line); border-left: 5px solid #f59e0b; border-radius: 12px; padding: 14px 18px; margin-top: 12px;}
.emo-card .label {font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); font-weight: 600;}
.emo-card .text {font-size: 1.15rem; font-weight: 600; margin-top: 4px; color: var(--ink);}
.emo-card .sub {font-size: .8rem; color: var(--muted); margin-top: 4px;}
.note {border-radius: 8px; padding: 10px 14px; margin-top: 12px; font-size: .86rem; color: var(--ink);
       background: var(--surface-2); border: 1px solid var(--line); border-left: 3px solid var(--warn);}
.note.err {border-left-color: var(--bad);}

.working {text-align: center; padding: 56px 20px; color: var(--ink);}
.spinner {width: 34px; height: 34px; margin: 0 auto 14px; border-radius: 50%;
          border: 3px solid var(--line); border-top-color: var(--accent); animation: spin .8s linear infinite;}
@keyframes spin {to {transform: rotate(360deg);}}
.steps {display: flex; justify-content: center; gap: 6px; margin-top: 14px; flex-wrap: wrap;}
.step {padding: 3px 11px; border-radius: 6px; font-size: .78rem; background: var(--surface-2);
       border: 1px solid var(--line); color: var(--muted);}
.step.on {background: var(--accent); border-color: var(--accent); color: #fff;}
.step.done {color: var(--ok); border-color: var(--ok);}

.pbar {height: 12px; border-radius: 99px; background: var(--line); overflow: hidden; margin: 6px auto 4px; max-width: 420px;}
.pbar > span {display: block; height: 100%; border-radius: 99px; background: var(--accent); transition: width .3s;}
.pct-big {font-size: 1.9rem; font-weight: 700; margin-bottom: 2px;}
.pinfo {font-size: .82rem; color: var(--muted);}
.step small {opacity: .85; margin-left: 4px;}

.chips {display: flex; flex-wrap: wrap; gap: 8px;}
.chip {padding: 4px 11px; border-radius: 6px; font-size: .82rem; border: 1px solid var(--line);
       background: var(--surface-2); color: var(--ink);}

.tips {display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px;}
.tip {border-radius: 10px; padding: 16px; border: 1px solid var(--line); background: var(--surface);
      font-size: .88rem; color: var(--muted); border-top: 3px solid var(--accent);}
.tip b {display: block; margin-bottom: 4px; color: var(--ink); font-size: .95rem;}

.stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 22px;}
.stat {border-radius: 10px; padding: 16px 18px; border: 1px solid var(--line); background: var(--surface);}
.stat .v {font-size: 1.9rem; font-weight: 700; line-height: 1.1; color: var(--accent); font-variant-numeric: tabular-nums;}
.stat .k {font-size: .78rem; color: var(--muted); margin-top: 4px;}
.acc-row {margin-bottom: 12px;}
.acc-row .top {display: flex; justify-content: space-between; font-size: .86rem; margin-bottom: 5px; color: var(--ink);}

.flow {display: flex; flex-direction: column; gap: 10px;}
.flow .st {display: grid; grid-template-columns: 34px 1fr; gap: 14px; align-items: start; padding: 14px 16px;
           border-radius: 10px; border: 1px solid var(--line); background: var(--surface);}
.flow .num {width: 28px; height: 28px; border-radius: 6px; background: var(--ink); color: var(--surface);
            display: grid; place-items: center; font-weight: 700; font-size: .85rem;}
.flow .st b {display: block; color: var(--ink);} .flow .st span {font-size: .86rem; color: var(--muted);}
"""

HERO = """
<div class="hero">
  <h1>Indian Sign Language to English</h1>
  <p>Record or upload a short video of signs and get a natural English sentence.</p>
  <div class="pills"><span class="pill">Pose and hand tracking</span><span class="pill">Word recognition</span>
  <span class="pill">Language-model sentence</span></div>
</div>
"""

TIPS = """
<div class="tips">
  <div class="tip"><b>Good light</b>Face the light so your hands are clearly visible.</div>
  <div class="tip"><b>Frame yourself</b>Keep your head, shoulders and both hands in the picture.</div>
  <div class="tip"><b>Start at rest</b>Begin with both hands down at your sides.</div>
  <div class="tip"><b>Pause between words</b>Lower both hands for about half a second before the next sign.</div>
</div>
"""

EMPTY = ('<div class="res-empty"><span class="t">Your translation will appear here</span>'
         '<p>Upload, record or pick a demo video, then press <b>Translate</b>.</p></div>')



WORKING = """
<div class="flow">
  <div class="st"><div class="num">1</div><div><b>Video → landmarks</b><span>MediaPipe tracks 6 upper-body pose points and 21 points on each hand in every frame. Positions are normalised to your shoulders, and velocity and acceleration are added (810 features per frame).</span></div></div>
  <div class="st"><div class="num">2</div><div><b>Split into signs</b><span>Between signs you lower both hands. The app finds these rests from wrist height and stillness, and cuts the video into one clip per sign.</span></div></div>
  <div class="st"><div class="num">3</div><div><b>Recognise each word</b><span>A TCN + BiGRU network with attention pooling classifies every clip as one of 50 INCLUDE words and gives a confidence and runner-up guesses.</span></div></div>
  <div class="st"><div class="num">4</div><div><b>Build the sentence</b><span>ISL has no articles or tense endings, so a language model (local Qwen2.5-1.5B or Claude) turns the words into fluent English. Low-confidence signs are given as options and the model picks the one that fits.</span></div></div>
</div>
"""


def acc_bar(label: str, value: float, color: str = "var(--accent)") -> str:
    return (f'<div class="acc-row"><div class="top"><span>{label}</span><b>{value:.1f}%</b></div>'
            f'<div class="bar"><span style="width:{value}%;background:{color}"></span></div></div>')


ACCURACY = (
    '<div class="stats">'
    '<div class="stat"><div class="v">98.4%</div><div class="k">Word accuracy (test top-1)</div></div>'
    '<div class="stat"><div class="v">100%</div><div class="k">Validation top-1 (77 clips)</div></div>'
    '<div class="stat"><div class="v">97.2%</div><div class="k">Sentence word accuracy</div></div>'
    '<div class="stat"><div class="v">90.0%</div><div class="k">Sentences exactly right</div></div>'
    '</div>'
    '<div class="sec-title">Sentence-level results (300 synthetic sentences of 2–5 test clips)</div>'
    + acc_bar("Sign count correct", 100.0)
    + acc_bar("Word accuracy – height + still rule (used by the app)", 97.2)
    + acc_bar("Word accuracy – height only", 96.2, "var(--muted)")
    + acc_bar("Word accuracy – true boundaries (upper limit)", 98.8, "var(--muted)")
    + acc_bar("Exact sentence – height + still rule", 90.0, "var(--muted)")
    + acc_bar("Exact sentence – height only", 87.0, "var(--muted)")
    + acc_bar("Exact sentence – true boundaries (upper limit)", 95.7, "var(--muted)")
    + '<div class="sec-title" style="margin-top:18px">Model</div>'
    '<div class="chips"><span class="chip">INCLUDE-50 · 50 words</span><span class="chip">943 videos: 675 train / 77 val / 191 test</span>'
    '<span class="chip">TCN (4 layers) + BiGRU (2 layers) + attention</span><span class="chip">810 features per frame</span>'
    '<span class="chip">Best epoch 64</span></div>'
)


def progress_html(stages: list, idx: int, frac: float, elapsed: float, estimated: bool = False) -> str:
    """
    Progress card: overall percentage, a bar, and the stage list with each finished stage ticked.
    stages: [(name, weight)], weights sum to 1; idx = current stage; frac = progress inside it (0-1).
    """
    frac = max(0.0, min(1.0, frac))
    overall = sum(w for _, w in stages[:idx]) + stages[idx][1] * frac
    pct = int(round(100 * overall))
    name = stages[idx][0]
    if estimated:
        detail = f"{name}: about {int(100 * frac)}% (estimate) · {elapsed:.0f} s elapsed"
    elif frac > 0.03:
        left = elapsed * (1 - frac) / frac
        detail = f"{name}: {int(100 * frac)}% · {elapsed:.0f} s elapsed · about {left:.0f} s left in this step"
    else:
        detail = f"{name}: starting… · {elapsed:.0f} s elapsed"
    steps = ""
    for i, (n, _) in enumerate(stages):
        if i < idx:
            steps += f'<span class="step done">✓ {n}<small>100%</small></span>'
        elif i == idx:
            steps += f'<span class="step on">{n}<small>{int(100 * frac)}%</small></span>'
        else:
            steps += f'<span class="step">{n}</span>'
    return (f'<div class="working"><div class="pct-big">{pct}%</div>'
            f'<div class="pbar"><span style="width:{pct}%"></span></div>'
            f'<div class="pinfo">{detail}</div><div class="steps">{steps}</div></div>')


def error_html(message: str) -> str:
    return f'<div class="note err">{escape(message)}</div>'


def conf_color(c: float) -> str:
    return "var(--ok)" if c >= 0.75 else "var(--warn)" if c >= 0.5 else "var(--bad)"


def result_html(sentence: str, signs: list, fps: float, notes: list, emotion=None, final: str = "") -> str:
    safe = escape(sentence)
    js_text = json.dumps(sentence).replace('"', "&quot;")
    rows = ""
    for i, s in enumerate(signs, 1):
        alts = ", ".join(f"{escape(w)} {p:.0%}" for w, p in s['top'][1:3])
        col = conf_color(s["confidence"])
        rows += (f'<div class="sign-row"><div class="n">{i}</div>'
                 f'<div><div class="w">{escape(s["word"])}</div>'
                 f'<div class="sub">{s["start"] / fps:.1f}–{s["end"] / fps:.1f} s'
                 f'{" · also: " + alts if alts else ""}'
                 f'{" · face: " + s["emotion"]["emotion"] + " " + format(s["emotion"]["confidence"], ".0%") if s.get("emotion") else ""}</div></div>'
                 f'<div><div class="bar"><span style="width:{s["confidence"]:.0%};background:{col}"></span></div>'
                 f'<div class="pct" style="color:{col}">{s["confidence"]:.0%}</div></div></div>')
    note_html = "".join(f'<div class="note">{escape(n)}</div>' for n in notes)
    emo_html = ""
    if final:
        top = (f'{escape(emotion["emotion"])} ({emotion["confidence"]:.0%} confidence)' if emotion
               else "face not detected")
        emo_html = (f'<div class="emo-card"><div class="label">Signer emotion (face) + sentence</div>'
                    f'<div class="text">{escape(final)}</div><div class="sub">Detected emotion: {top}</div></div>')
    return (f'<div class="res-sentence"><div class="label">English sentence</div><div class="text">{safe}</div>'
            f'<div class="res-actions">'
            f'<button onclick="navigator.clipboard.writeText({js_text});this.innerText=\'Copied\'">Copy</button>'
            f'<button onclick="speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance({js_text}))">Speak</button>'
            f'</div></div>{emo_html}<div class="sec-title">Recognised signs ({len(signs)})</div>{rows}{note_html}')


def ffmpeg_path():
    """System ffmpeg, else the one bundled with the imageio-ffmpeg package (Windows), else None."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def standard_video(path: str) -> str:
    """
    Re-encode to a constant 30 fps MP4. Browser webcam recordings (.webm) often
    report no frame count or a wrong frame rate, which breaks frame sampling.
    Returns the input path if ffmpeg is not available.
    """
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        return path
    out = os.path.join(tempfile.mkdtemp(prefix="isl_"), "video.mp4")
    result = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", path, "-r", "30", "-an",
         "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", out],
        capture_output=True, text=True)
    return out if result.returncode == 0 and os.path.exists(out) else path


class TranslatorApp:
    def __init__(self, subset: int = 50, default_backend: str = "local", device=None, local_llm=None):
        self.subset = subset
        self.recognizer = SignRecognizer(subset=subset, device=device)
        self.fps = self.recognizer.config.preprocessing.target_fps
        self.default_backend = default_backend
        self.local_llm = local_llm
        self.builders = {}
        self.emotion = None
        if emotion_recognizer.available():
            try:
                self.emotion = emotion_recognizer.EmotionRecognizer(device=device)
            except Exception as e:
                print(f"Emotion model not loaded: {e}")

    def builder(self, backend: str) -> SentenceBuilder:
        if backend not in self.builders:
            self.builders[backend] = SentenceBuilder(backend, model=self.local_llm if backend == "local" else None)
        return self.builders[backend]

    def _stage(self, fn, stages, idx, estimate_s=None):
        """
        Run fn(progress) in a thread and yield a progress card every 0.3 s until it finishes.
        progress(f) reports the fraction done (0-1). With no callback inside fn (e.g. the language model),
        pass estimate_s: the bar then follows an estimated curve that never passes 95 % until fn is done.
        Use as:  result = yield from self._stage(...)   (the yielded values are HTML strings)
        """
        box, out = {"p": 0.0}, {}

        def target():
            try:
                out["v"] = fn(lambda f: box.__setitem__("p", max(0.0, min(1.0, f))))
            except BaseException as e:  # re-raised in the caller's thread
                out["e"] = e
        thread = threading.Thread(target=target, daemon=True)
        t0 = time.time()
        thread.start()
        while thread.is_alive():
            elapsed = time.time() - t0
            frac = 0.95 * (1 - math.exp(-elapsed / estimate_s)) if estimate_s else box["p"]
            yield progress_html(stages, idx, frac, elapsed, estimated=bool(estimate_s))
            thread.join(0.3)
        if "e" in out:
            raise out["e"]
        return out.get("v")

    def translate(self, video_path, backend, use_emotion=True):
        if not video_path:
            yield error_html("Upload or record a video first.")
            return
        with_emotion = bool(use_emotion and self.emotion is not None)
        weights = ([("Reading video", .40), ("Recognising signs", .05), ("Reading emotion", .20), ("Building sentence", .35)]
                   if with_emotion else
                   [("Reading video", .55), ("Recognising signs", .05), ("Building sentence", .40)])
        i_sent = len(weights) - 1
        yield progress_html(weights, 0, 0.0, 0.0)

        # 1. Reading video: ffmpeg re-encode (first 10 %), then MediaPipe landmarks frame by frame
        def read_video(progress):
            progress(0.02)
            video = standard_video(video_path)
            progress(0.10)
            feats = self.recognizer.video_features(video, progress=lambda f: progress(0.10 + 0.90 * f))
            return video, feats
        video, feats = yield from self._stage(read_video, weights, 0)

        # 2. Recognising signs: split at the rests and classify each clip
        signs = yield from self._stage(lambda progress: self.recognizer.recognize(feats), weights, 1, estimate_s=3)
        if not signs:
            yield error_html("No signs found. Make sure your upper body and hands are visible, "
                             "and that you raise your hands to sign.")
            return

        # 3. Reading emotion (optional): face detection + emotion model over the video
        notes, emotion, final = [], None, ""
        timeline = None
        if with_emotion:
            timeline = yield from self._stage(lambda progress: self.emotion.video_timeline(video, progress=progress),
                                              weights, 2)
        elif use_emotion:
            notes.append("Emotion model not found: copy the trained .pt files into emotion_fer/checkpoints/ to enable it.")

        # 4. Building sentence: the language model gives no progress, so the bar follows an estimate
        builder = self.builder(backend)
        first_local = backend == "local" and builder._pipe is None   # first use also loads the model
        estimate = 8 if backend == "claude" else (150 if first_local else 60)
        sentence = yield from self._stage(lambda progress: builder.build(signs), weights, i_sent, estimate_s=estimate)

        if timeline is not None:
            assign_sign_emotions(signs, timeline, self.fps, self.emotion.summarize)
            emotion = overall_emotion(signs, timeline, self.fps, self.emotion.summarize)
            final = fuse_text(sentence, emotion)
        unsure = [s['word'] for s in signs if s['confidence'] < 0.6]
        if unsure:
            notes.append("Not sure about: " + ", ".join(unsure) + " (the language model chose between the top guesses).")
        if builder.last_error:
            notes.append(f"Language model unavailable ({builder.last_error}); showing the signs as a plain sentence.")
        self.log({'video': os.path.basename(str(video_path)), 'backend': backend, 'sentence': sentence,
                  'signs': [{'word': s['word'], 'confidence': round(s['confidence'], 3), 'top': s['top'][:3],
                             'seconds': [round(s['start'] / self.fps, 2), round(s['end'] / self.fps, 2)]}
                            for s in signs],
                  'llm_error': builder.last_error,
                  'emotion': emotion, 'final': final})
        yield result_html(sentence, signs, self.fps, notes, emotion, final)

    def log(self, entry: dict):
        """Append one translation to include<subset>/app_log.jsonl (never breaks the app)."""
        try:
            entry = {'time': datetime.now().isoformat(timespec='seconds'), **entry}
            path = os.path.join(include_dirs(self.recognizer.config, self.subset)['output'], 'app_log.jsonl')
            with open(path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            print(f"Could not write the app log: {e}")

    @property
    def demo_folder(self) -> str:
        return os.path.join(include_dirs(self.recognizer.config, self.subset)['output'], 'demo_videos')

    def demo_videos(self):
        """Videos made by make_demo_videos.py, if any."""
        if not os.path.isdir(self.demo_folder):
            return []
        return [[os.path.join(self.demo_folder, f)] for f in sorted(os.listdir(self.demo_folder)) if f.endswith('.mp4')]

    def build_ui(self, css: str = None, theme=None) -> gr.Blocks:
        extra = {k: v for k, v in (("css", css), ("theme", theme)) if v is not None}
        with gr.Blocks(title="ISL to English", fill_width=True, **extra) as demo:
            gr.HTML(HERO)
            with gr.Tabs():
                with gr.Tab("Translate"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="card"):
                            video = gr.Video(label="Your video", sources=["upload", "webcam"], height=340)
                            backend = gr.Radio(["local", "claude"], value=self.default_backend,
                                               label="Sentence model",
                                               info="local: free, runs on this PC · claude: faster, needs ANTHROPIC_API_KEY")
                            use_emotion = gr.Checkbox(value=True, label="Also read the signer's facial emotion",
                                                      info="Needs the trained emotion model in emotion_fer/checkpoints/")
                            button = gr.Button("Translate", variant="primary", elem_classes="translate-btn")
                            demos = self.demo_videos()
                            if demos:
                                gr.Examples(demos, inputs=[video], label="Try a demo video")
                        with gr.Column(scale=6, elem_classes="card"):
                            output = gr.HTML(EMPTY)
                with gr.Tab("How to sign"):
                    gr.HTML(TIPS)
                with gr.Tab("How it works"):
                    gr.HTML(WORKING)
                with gr.Tab("Model accuracy"):
                    gr.HTML(ACCURACY)
            button.click(self.translate, inputs=[video, backend, use_emotion], outputs=[output], show_progress="hidden")
            video.clear(lambda: EMPTY, outputs=[output])
        return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ISL video -> English sentence web app")
    parser.add_argument('--subset', type=int, default=50, choices=[50, 263])
    parser.add_argument('--backend', type=str, default='local', choices=['local', 'claude'])
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--share', action='store_true', help='Create a public gradio.live link (needed in Colab)')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--llm', type=str, default=None, help='Local language model (default: Qwen2.5-1.5B-Instruct)')
    parser.add_argument('--inbrowser', action='store_true', help='Open the app in the browser when it starts')
    args = parser.parse_args()

    from config import get_config
    dirs = include_dirs(get_config(), args.subset)
    needed = [os.path.join(dirs['checkpoints'], 'best_classifier.pt'), os.path.join(dirs['output'], 'labels.json')]
    missing = [p for p in needed if not os.path.exists(p)]
    if missing:
        print("The trained model is missing. Download these files from Google Drive "
              f"(MyDrive/ISL_CSLTR/outputs/include{args.subset}/...) and put them here:")
        for p in missing:
            print("   ", p)
        print(f"Optional: the demo videos from MyDrive/ISL_CSLTR/outputs/include{args.subset}/demo_videos/*.mp4 "
              f"into {os.path.join(dirs['output'], 'demo_videos')}")
        sys.exit(1)

    app = TranslatorApp(args.subset, args.backend, args.device, args.llm)
    # The demo videos live outside the app folder, so Gradio must be allowed to serve them
    options = dict(share=args.share, server_port=args.port, show_error=True, allowed_paths=[app.demo_folder],
                   inbrowser=args.inbrowser)
    theme = gr.themes.Soft(**THEME_KW)
    try:  # Gradio 6 takes css/theme in launch(), Gradio 5 in Blocks()
        app.build_ui().launch(css=CSS, theme=theme, **options)
    except TypeError:
        app.build_ui(CSS, theme).launch(**options)
