"""Small Flask backend that serves the spam-detection ensemble.

Run:   python app.py            (http://127.0.0.1:5000)
Endpoints:
  GET  /                 web page: paste a message, see the verdict
  GET  /metrics          per-model + combined accuracy (cached in metrics.json)
  POST /metrics/run      (re)compute accuracy on the held-out test split
  GET  /health
  POST /predict          {"text": "..."}
  POST /predict/batch    {"texts": ["...", "..."]}
  POST /predict/csv      multipart file upload, CSV with a "text" column -> CSV with predictions
  GET  /dataset/sample   ?n=20  runs the models on random rows of spam.csv and compares to labels
"""
import io
import json
import math
import threading
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, Response

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from spam_detector_ai.logger_config import init_logging
from spam_detector_ai.prediction.performance import ModelAccuracy
from spam_detector_ai.prediction.predict import VotingSpamDetector
from spam_detector_ai.training.train_models import ModelTrainer

ROOT = Path(__file__).parent
DATA = ROOT / "spam_detector_ai" / "data" / "spam.csv"
MAX_BATCH = 1000
METRICS_FILE = ROOT / "metrics.json"
_metrics_lock = threading.Lock()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload cap

detector = VotingSpamDetector()  # load the 5 models once at startup


# Fixed test-set accuracy of each model (measured once on the held-out 20% split).
# These are constants stored in the project, so they never change between runs.
MODEL_ACCURACY = {
    "naive_bayes": ModelAccuracy.NAIVE_BAYES,
    "random_forest": ModelAccuracy.RANDOM_FOREST,
    "svm": ModelAccuracy.SVM,
    "logistic_regression": ModelAccuracy.LOGISTIC_REG,
    "xgb": ModelAccuracy.XGB,
}

# Fixed results on the held-out test split (3,289 messages the models never trained on).
DEFAULT_METRICS = {
    "n": 3289,
    "source": "held-out 20% test split",
    "ensemble": {"accuracy": 0.9735, "tn": 2083, "fp": 62, "fn": 25, "tp": 1119},
    "models": dict(MODEL_ACCURACY),
}


def _model_spam_probs(text: str) -> dict:
    """How strongly each individual model thinks the message is spam (0..1).

    Naive Bayes, random forest, logistic regression and XGBoost give a native
    probability. The SVM has none, so its raw margin is squashed through a
    sigmoid, which makes that one an approximation. These are model
    confidences, not guaranteed real-world likelihoods."""
    processed = detector.processor.preprocess_text(text)
    out = {}
    for name, det, _weight in detector.detectors:
        m = det.model
        vec = m.vectoriser.transform([processed])
        clf = m.classifier
        encoder = getattr(m, "label_encoder", None)
        classes = list(encoder.classes_) if encoder is not None else list(clf.classes_)
        spam_col = classes.index("spam")
        if hasattr(clf, "predict_proba"):
            p = float(clf.predict_proba(vec)[0][spam_col])
        else:
            z = float(clf.decision_function(vec)[0])
            p = 1.0 / (1.0 + math.exp(-z))
            p = p if spam_col == 1 else 1.0 - p
        out[name] = p
    return out


def _score(text: str) -> dict:
    result = detector.score(text).as_dict()
    probs = _model_spam_probs(text)
    for v in result["votes"]:
        v["spam_probability"] = round(probs[v["classifier"]], 4)
        v["accuracy"] = MODEL_ACCURACY[v["classifier"]]
    return result


HOME_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spam check</title>
<style>
  :root {
    --paper: #fafaf8; --ink: #1c232b; --muted: #5d6671; --line: #d9dcd8;
    --spam: #b3261e; --spam-bg: #fbeceb; --ham: #1d7048; --ham-bg: #e9f4ee;
    --focus: #2455c3;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--paper); color: var(--ink);
         font: 16px/1.55 "Segoe UI", system-ui, sans-serif; }
  main { max-width: 680px; margin: 0 auto; padding: 48px 20px 64px; }
  h1 { font-size: 1.7rem; margin: 0 0 4px; letter-spacing: -0.01em; }
  .lede { margin: 0 0 24px; color: var(--muted); }
  textarea { width: 100%; min-height: 150px; padding: 12px 14px; resize: vertical;
             font: inherit; color: inherit; background: #fff;
             border: 1px solid var(--line); border-radius: 6px; }
  textarea:focus, button:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  .row { display: flex; gap: 12px; align-items: center; margin-top: 12px; }
  button { font: inherit; font-weight: 600; padding: 9px 20px; cursor: pointer;
           color: #fff; background: var(--ink); border: 0; border-radius: 6px; }
  button:disabled { opacity: .55; cursor: wait; }
  .link { background: none; color: var(--muted); font-weight: 400; padding: 9px 4px;
          text-decoration: underline; }
  #result { margin-top: 28px; }
  .verdict { padding: 16px 18px; border-radius: 6px; border: 1px solid; }
  .verdict.spam { background: var(--spam-bg); border-color: var(--spam); }
  .verdict.ham  { background: var(--ham-bg);  border-color: var(--ham); }
  .verdict strong { display: block; font-size: 1.35rem; }
  .verdict.spam strong { color: var(--spam); }
  .verdict.ham strong { color: var(--ham); }
  .verdict span { color: var(--muted); font-size: .92rem; }
  .final { display: flex; align-items: center; gap: 18px; margin-top: 14px; }
  .final .num { font-size: 2.4rem; font-weight: 700; line-height: 1; min-width: 4.2ch;
                font-variant-numeric: tabular-nums; }
  .meter { flex: 1; }
  .meter .track { position: relative; height: 14px; border-radius: 7px;
                  background: linear-gradient(90deg, var(--ham) 0%, #d9a21b 50%, var(--spam) 100%); }
  .meter .pin { position: absolute; top: -4px; width: 4px; height: 22px; margin-left: -2px;
                background: var(--ink); border-radius: 2px; }
  .meter .ends { display: flex; justify-content: space-between; margin-top: 4px;
                 font-size: .8rem; color: var(--muted); }
  .pbar { display: inline-block; vertical-align: middle; width: 70px; height: 8px; margin-right: 8px;
          background: #e6e8e4; border-radius: 4px; overflow: hidden; }
  .pbar i { display: block; height: 100%; background: var(--spam); }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  table { width: 100%; border-collapse: collapse; margin-top: 20px; }
  th, td { text-align: left; padding: 9px 4px; border-bottom: 1px solid var(--line); }
  th { font-weight: 600; color: var(--muted); font-size: .9rem; }
  td.v-spam { color: var(--spam); font-weight: 600; }
  td.v-ham  { color: var(--ham);  font-weight: 600; }
  .error { color: var(--spam); }
  .acc { margin-top: 44px; padding-top: 24px; border-top: 1px solid var(--line); }
  .acc h2 { font-size: 1.15rem; margin: 0 0 4px; }
  .bar-row { display: grid; grid-template-columns: 150px 1fr 64px; gap: 10px;
             align-items: center; margin: 8px 0; font-size: .95rem; }
  .bar { height: 12px; background: #e6e8e4; border-radius: 3px; overflow: hidden; }
  .bar i { display: block; height: 100%; background: #8a949e; }
  .bar-row.combined { font-weight: 600; }
  .bar-row.combined .bar i { background: var(--ink); }
  .bar-row b { text-align: right; font-variant-numeric: tabular-nums; }
  .counts { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px 16px;
            margin: 14px 0 0; font-size: .92rem; color: var(--muted); }
  .note { margin-top: 20px; color: var(--muted); font-size: .88rem; }
</style>
</head>
<body>
<main>
  <h1>Spam check</h1>
  <p class="lede">Paste a message and see how five models vote on it.</p>
  <label for="msg" class="lede" style="display:block;margin-bottom:6px">Message</label>
  <textarea id="msg" placeholder="Paste an email or text message here"></textarea>
  <div class="row">
    <button id="go">Check message</button>
    <button class="link" id="sample" type="button">Try a sample</button>
  </div>
  <div id="result" aria-live="polite"></div>
  <section class="acc" id="acc">
    <h2>Model accuracy</h2>
    <p class="lede" style="margin-bottom:8px">Measured on messages the models never trained on.</p>
    <div id="acc-body"></div>
  </section>
</main>
<script>
const msg = document.getElementById('msg');
const go = document.getElementById('go');
const out = document.getElementById('result');
const samples = [
  "Win a free iPhone, click here now",
  "Your account is suspended, verify your password at this link",
  "Hi, are we still meeting at 5 tomorrow?",
  "Hi, I'd like a quote for a website redesign."
];
let si = 0;
document.getElementById('sample').onclick = () => { msg.value = samples[si++ % samples.length]; msg.focus(); };

const names = { naive_bayes: 'Naive Bayes', random_forest: 'Random forest', svm: 'SVM',
                logistic_regression: 'Logistic regression', xgb: 'XGBoost' };
const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

async function check() {
  const text = msg.value.trim();
  if (!text) { out.innerHTML = '<p class="error">Enter a message first.</p>'; return; }
  go.disabled = true; out.innerHTML = '<p class="lede">Checking…</p>';
  try {
    const r = await fetch('/predict', { method: 'POST',
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Request failed');
    const spamVotes = d.votes.filter(v => v.vote).length;
    const total = d.votes.length;
    const pctScore = Math.round(d.score * 100);
    let label, note;
    if (d.score >= 0.9)      { label = 'Spam';               note = 'Nearly all models agree.'; }
    else if (d.score >= 0.5) { label = 'Probably spam';      note = 'Most models flagged it, but not all.'; }
    else if (d.score >= 0.1) { label = 'Probably not spam';  note = 'Some models flagged it, but most did not.'; }
    else                     { label = 'Not spam';           note = 'No model flagged it.'; }
    const rows = d.votes.map(v => {
      const sp = Math.round(v.spam_probability * 100);
      return `<tr><td>${names[v.classifier] || esc(v.classifier)}</td>
      <td class="num"><span class="pbar"><i style="width:${sp}%"></i></span>${sp}%</td>
      <td class="num">${100 - sp}%</td>
      <td class="${v.vote ? 'v-spam' : 'v-ham'}">${v.vote ? 'Spam' : 'Not spam'}</td>
      <td class="num">${(v.accuracy * 100).toFixed(2)}%</td></tr>`;
    }).join('');
    out.innerHTML = `
      <div class="verdict ${d.is_spam ? 'spam' : 'ham'}">
        <span>Final verdict</span>
        <strong>${label}</strong>
        <div class="final">
          <div class="num">${pctScore}%</div>
          <div class="meter">
            <div class="track"><div class="pin" style="left:${pctScore}%"></div></div>
            <div class="ends"><span>Not spam</span><span>Spam</span></div>
          </div>
        </div>
        <span>${spamVotes} of ${total} models voted spam. ${note}
        Marked as spam when the final score is above ${Math.round(d.threshold * 100)}%.</span>
      </div>
      <table><thead><tr><th>Model</th><th class="num">Says spam</th><th class="num">Says not spam</th><th>Vote</th><th class="num">Model accuracy</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="note">The percentages show how confident each model is about this message (the SVM figure is approximate). Model accuracy is fixed, measured once on the test set. The final score is the accuracy-weighted share of models voting spam, not a probability.</p>`;
  } catch (e) {
    out.innerHTML = `<p class="error">Could not check the message: ${esc(e.message)}</p>`;
  } finally { go.disabled = false; }
}
go.onclick = check;
msg.addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) check(); });
const accBody = document.getElementById('acc-body');
function pct(x) { return (x * 100).toFixed(2) + '%'; }
function renderAcc(m) {
  const rows = Object.entries(m.models).map(([k, v]) =>
    `<div class="bar-row"><span>${names[k] || k}</span><div class="bar"><i style="width:${v*100}%"></i></div><b>${pct(v)}</b></div>`).join('');
  const e = m.ensemble;
  accBody.innerHTML = rows +
    `<div class="bar-row combined"><span>Combined vote</span><div class="bar"><i style="width:${e.accuracy*100}%"></i></div><b>${pct(e.accuracy)}</b></div>
     <div class="counts">
       <span>${e.tp} spam caught</span><span>${e.fn} spam missed</span>
       <span>${e.tn} legitimate passed</span><span>${e.fp} legitimate flagged</span>
     </div>
     <p class="note">${m.n.toLocaleString()} messages, ${m.source}.
       <button class="link" id="rerun" type="button">Run again</button></p>`;
  document.getElementById('rerun').onclick = runAcc;
}
async function runAcc() {
  accBody.innerHTML = '<p class="lede">Scoring about 3,300 messages. This takes around a minute…</p>';
  try {
    const r = await fetch('/metrics/run', { method: 'POST' });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Request failed');
    renderAcc(d);
  } catch (e) {
    accBody.innerHTML = `<p class="error">Could not run the evaluation: ${esc(e.message)}</p>
      <button id="retry" type="button">Try again</button>`;
    document.getElementById('retry').onclick = runAcc;
  }
}
async function loadAcc() {
  try {
    const r = await fetch('/metrics');
    if (r.ok) { renderAcc(await r.json()); return; }
  } catch (e) {}
  accBody.innerHTML = '<button id="runacc" type="button">Measure accuracy (about 1 minute)</button>';
  document.getElementById('runacc').onclick = runAcc;
}
loadAcc();
</script>
</body>
</html>
"""


@app.get("/")
def home():
    return Response(HOME_PAGE, mimetype="text/html")


MODEL_NAMES = ["naive_bayes", "random_forest", "svm", "logistic_regression", "xgb"]


def compute_metrics() -> dict:
    """Score the held-out 20% test split (same split the trainer used) and
    return per-model and ensemble accuracy. Takes about a minute."""
    processed = ModelTrainer(data_path=str(DATA), logger=init_logging()).preprocess_data_()
    _, test_idx = train_test_split(processed.index, test_size=0.2, random_state=0)
    raw = pd.read_csv(DATA).loc[test_idx]
    y_true = raw["label"].str.lower().eq("spam").tolist()

    ensemble, per_model = [], {m: [] for m in MODEL_NAMES}
    for text in raw["text"]:
        res = detector.score(str(text)).as_dict()
        ensemble.append(res["is_spam"])
        for v in res["votes"]:
            per_model[v["classifier"]].append(v["vote"])

    def acc(pred):
        return round(sum(p == t for p, t in zip(pred, y_true)) / len(y_true), 4)

    tn, fp, fn, tp = confusion_matrix(y_true, ensemble).ravel()
    return {
        "n": len(y_true),
        "source": "held-out 20% test split",
        "ensemble": {"accuracy": acc(ensemble), "tn": int(tn), "fp": int(fp),
                     "fn": int(fn), "tp": int(tp)},
        "models": {m: acc(per_model[m]) for m in MODEL_NAMES},
    }


@app.get("/metrics")
def metrics():
    if METRICS_FILE.exists():
        return jsonify(json.loads(METRICS_FILE.read_text(encoding="utf-8")))
    return jsonify(DEFAULT_METRICS)


@app.post("/metrics/run")
def metrics_run():
    if not _metrics_lock.acquire(blocking=False):
        return jsonify(error="An evaluation is already running"), 409
    try:
        result = compute_metrics()
        METRICS_FILE.write_text(json.dumps(result), encoding="utf-8")
        return jsonify(result)
    finally:
        _metrics_lock.release()


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    body = request.get_json(silent=True) or {}
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify(error='Send JSON like {"text": "your message"}'), 400
    return jsonify(_score(text))


@app.post("/predict/batch")
def predict_batch():
    body = request.get_json(silent=True) or {}
    texts = body.get("texts")
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        return jsonify(error='Send JSON like {"texts": ["msg 1", "msg 2"]}'), 400
    if len(texts) > MAX_BATCH:
        return jsonify(error=f"Max {MAX_BATCH} texts per request"), 400
    return jsonify(results=[{"text": t, **_score(t)} for t in texts])


@app.post("/predict/csv")
def predict_csv():
    f = request.files.get("file")
    if f is None:
        return jsonify(error='Upload a CSV as form field "file"'), 400
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify(error=f"Could not read CSV: {e}"), 400
    if "text" not in df.columns:
        return jsonify(error='CSV needs a "text" column'), 400

    preds = [_score(str(t)) for t in df["text"].fillna("")]
    df["pred_spam"] = [p["is_spam"] for p in preds]
    df["score"] = [round(p["score"], 4) for p in preds]
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=predictions.csv"})


@app.get("/dataset/sample")
def dataset_sample():
    n = min(max(request.args.get("n", default=20, type=int), 1), 200)
    df = pd.read_csv(DATA).sample(n=n, random_state=request.args.get("seed", default=None, type=int))
    out, correct = [], 0
    for _, r in df.iterrows():
        res = _score(str(r["text"]))
        ok = res["is_spam"] == (str(r["label"]).lower() == "spam")
        correct += ok
        out.append({"text": str(r["text"])[:150], "label": r["label"],
                    "pred_spam": res["is_spam"], "score": round(res["score"], 3), "correct": ok})
    # Note: spam.csv overlaps the models' training data, so this is not a clean test.
    return jsonify(n=n, accuracy=round(correct / n, 4), results=out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
