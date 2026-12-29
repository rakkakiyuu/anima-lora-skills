"""Visual triage. Scores are review hints, never automatic exclusions."""
import numpy as np
from PIL import Image


def panels(gray):
    """Suggest splits on continuous pale/dark gutters with content on both sides."""
    height, width = gray.shape
    result = []

    def split(x, y, w, h, depth):
        crop = gray[y:y+h, x:x+w]
        for axis, length in ((1, h), (0, w)):
            if depth >= 3 or length < 90:
                continue
            white = (crop > .94).mean(axis=axis) > .98
            black = (crop < .06).mean(axis=axis) > .98
            runs = np.flatnonzero(np.diff(np.r_[False, white | black, False]))
            for start, end in zip(runs[::2], runs[1::2]):
                if start < .2*length or end > .8*length or not 2 <= end-start <= .1*length:
                    continue
                parts = np.split(crop, [start, end], axis=1-axis)
                if min(parts[0].std(), parts[2].std()) < .09:
                    continue
                if axis:
                    split(x, y, w, start, depth+1)
                    split(x, y+end, w, h-end, depth+1)
                else:
                    split(x, y, start, h, depth+1)
                    split(x+end, y, w-end, h, depth+1)
                return
        result.append([int(x), int(y), int(x+w), int(y+h)])

    split(0, 0, width, height, 0)
    return result if len(result) > 1 else []


def measure(image):
    small = image.copy()
    small.thumbnail((448, 448))
    rgb = np.asarray(small, dtype=np.float32)/255
    lum = rgb @ np.array([.299, .587, .114], dtype=np.float32)
    chroma = np.ptp(rgb, axis=2)
    edge = np.hypot(*np.gradient(lum))
    white = (lum > .94) & (chroma < .07)
    color = (chroma > .1).mean()
    flags = []
    if color < .1:
        flags.append("low_chroma")
    if white.mean() > .4 and edge.mean() > .01:
        flags.append("possible_linework")
    if .05 < color < .55 and white.mean() > .35 and edge.mean() > .01:
        flags.append("possible_partial_color")
    if edge.mean() < .009:
        flags.append("low_detail")
    scale = np.array(image.size*2)/np.array(small.size*2)
    boxes = [np.rint(scale*b).astype(int).tolist() for b in panels(lum)]
    if boxes or panel_lines(lum):
        flags.append("possible_panels")
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    fingerprint = np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes().hex()
    vector = [lum.mean(), lum.std(), (lum < .25).mean(), chroma.mean(),
              chroma.std(), edge.mean(), (edge > .12).mean(), white.mean()]
    return flags, boxes, fingerprint, [round(float(v), 5) for v in vector]


class Detector:
    """Optional DB text probability map (PP-OCRv3 detection ONNX), CPU only."""
    def __init__(self, model):
        import onnxruntime as ort
        import cv2
        self.cv = cv2
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])

    def __call__(self, im):
        cv = self.cv
        w, h = im.size
        size = tuple(max(32, round(d * 736/max(w, h)/32)*32) for d in (w, h))
        arr = np.asarray(im.resize(size), dtype=np.float32)[:, :, ::-1]/255.
        arr = ((arr-[.485,.456,.406])/[.229,.224,.225]).astype("float32")
        name = self.session.get_inputs()[0].name
        prob = self.session.run(None, {name: arr.transpose(2,0,1)[None]})[0][0,0]
        contours, _ = cv.findContours((prob > .3).astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        boxes = []
        sy, sx = h/prob.shape[0], w/prob.shape[1]
        for contour in contours:
            x, y, a, b = cv.boundingRect(contour)
            if min(a,b) < 3 or a*b < 36 or prob[y:y+b,x:x+a].max() < .65:
                continue
            pad = min(a,b)*.35
            boxes.append([max(0,int((x-pad)*sx)), max(0,int((y-pad)*sy)),
                          min(w,int((x+a+pad)*sx)), min(h,int((y+b+pad)*sy))])
        return sorted(boxes)


def analyze(items):
    # Use one vote per work, including same-day variants and near duplicates.
    by_family = {}
    for row in items:
        by_family.setdefault(row["family"], []).append(row)
    reps = [min(group, key=lambda r: (len(r["text_boxes"]), -r["pixels"], r["path"]))
            for group in by_family.values()]
    if not reps:
        return [], []
    vectors = np.array([r["features"] for r in reps])
    med = np.median(vectors, axis=0)
    scale = np.maximum(np.percentile(vectors,75,axis=0)-np.percentile(vectors,25,axis=0), .025)
    data = np.clip((vectors-med)/scale, -4, 4)
    centers = [np.argmin(np.linalg.norm(data,axis=1))]
    # Exploratory appearance groups only. Avoid forcing splits on homogeneous sets.
    for _ in range(min(5, len(reps)//5)):
        distances = np.linalg.norm(data[:,None]-data[centers],axis=2).min(axis=1)
        if distances.max() < 2.5:
            break
        centers.append(int(distances.argmax()))
    c = data[centers]
    for _ in range(12):
        labels = np.linalg.norm(data[:,None]-c,axis=2).argmin(axis=1)
        c = np.array([data[labels==i].mean(axis=0) if np.any(labels==i) else v for i,v in enumerate(c)])
    for i,r in enumerate(reps):
        r["representative"] = True
        for row in by_family[r["family"]]:
            row["group"] = int(labels[i])+1
            if np.linalg.norm(data[i]) > 5:
                row["flags"].append("appearance_outlier")
    dated = sorted((r["date"],i) for i,r in enumerate(reps) if r["date"])
    n = len(dated)
    if n < 8:
        return reps, []
    window = min(20, max(3,n//6))
    order = [i for _,i in dated]
    changes = []
    for k in range(window,n-window+1):
        if dated[k-1][0] == dated[k][0]:
            continue
        left, right = data[order[k-window:k]], data[order[k:k+window]]
        delta = np.median(right,axis=0)-np.median(left,axis=0)
        score = float(np.linalg.norm(delta))
        if score >= 1:
            changes.append(dict(before=dated[k-1][0], after=dated[k][0], index=k,
                                window=window, score=round(score,3), delta=delta.round(3).tolist()))
    chosen = []
    for r in sorted(changes,key=lambda r:-r["score"]):
        if all(abs(r["index"]-x["index"])>=window for x in chosen):
            chosen.append(r)
    return reps, sorted(chosen[:5], key=lambda r:r["index"])

def panel_lines(lum):
    """Look for partial dividers or inset frames, never use these as crop coordinates."""
    for plane in (lum,lum.T):
        grad=np.abs(np.diff(plane,axis=0))
        height,width=grad.shape
        for strip in [grad, grad[:,:width*2//3],grad[:,width//3:]]:
            strong=(strip>.13).mean(axis=1)
            middle=strong[int(.1*height):int(.9*height)]
            if middle.size and middle.max()>.48:
                return True
    return False
