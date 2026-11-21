"""Turn emotion predictions into natural-language sentences (rule/template based, no extra model)."""
from collections import Counter

# adjective used in sentences, and a short descriptive clause
PHRASES = {
    "Angry":    ("angry",      "with a tense, frowning expression"),
    "Disgust":  ("disgusted",  "with a wrinkled nose and a look of distaste"),
    "Fear":     ("afraid",     "with wide, alarmed eyes"),
    "Happy":    ("happy",      "with a cheerful, smiling expression"),
    "Sad":      ("sad",        "with a downcast, gloomy expression"),
    "Surprise": ("surprised",  "with raised brows and an open look of astonishment"),
    "Neutral":  ("neutral",    "with a calm, relaxed expression"),
}
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]


def _certainty(p):
    if p >= 0.85: return "clearly looks"
    if p >= 0.60: return "seems to be"
    return "might be"


def describe_face(probs, classes):
    """probs: sequence of per-class probabilities -> one sentence for a single face."""
    order = sorted(range(len(classes)), key=lambda i: -probs[i])
    top, second = classes[order[0]], classes[order[1]]
    p1, p2 = float(probs[order[0]]), float(probs[order[1]])
    adj, clause = PHRASES[top]
    s = f"The person {_certainty(p1)} {adj} {clause} ({p1:.0%} confidence)"
    if p1 < 0.60 or p2 >= 0.25:
        s += f", though {PHRASES[second][0]} is also possible ({p2:.0%})"
    return s + "."


def describe_scene(faces, classes):
    """faces: list of probability vectors (one per detected face) -> multi-sentence paragraph."""
    if not faces:
        return "No face was detected in this photo, so I cannot tell what emotion is shown."
    if len(faces) == 1:
        return describe_face(faces[0], classes)
    parts = [f"I found {len(faces)} faces in the photo."]
    for i, pr in enumerate(faces):
        who = ORDINALS[i] if i < len(ORDINALS) else f"#{i + 1}"
        sent = describe_face(pr, classes).replace("The person", f"The {who} person", 1)
        parts.append(sent)
    tops = Counter(classes[max(range(len(classes)), key=lambda k: p[k])] for p in faces)
    (emo, cnt), = tops.most_common(1)
    if cnt == len(faces):
        parts.append(f"Overall, everyone appears {PHRASES[emo][0]}.")
    elif cnt > len(faces) / 2:
        parts.append(f"Overall, the group mostly seems {PHRASES[emo][0]}.")
    else:
        parts.append("Overall, the group shows a mix of emotions: "
                     + ", ".join(f"{n} {PHRASES[e][0]}" for e, n in tops.most_common()) + ".")
    return " ".join(parts)
