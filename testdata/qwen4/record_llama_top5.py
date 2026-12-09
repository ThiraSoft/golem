import json, subprocess, time, urllib.request, os, sys
LIB = os.path.expanduser("~/.local/lib/llama-qwen4-v1.1.1")
# QWEN4_MODEL picks the shards: the UD ones by default, the plain Q4_K_M for
# the *_plain.json references.
MODEL = os.environ.get("QWEN4_MODEL", "/mnt/data/llm_models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
PORT = 18112
# argv: the prompt (token ids as JSON, or a .txt the server tokenizes), the
# output, and optionally the first prompt length to record and the context.
# With a start the output is {"from": start, "ids": ..., "top": ...}.
START = int(sys.argv[3]) if len(sys.argv) > 3 else 1
CTX = sys.argv[4] if len(sys.argv) > 4 else "4096"
ids = None if sys.argv[1].endswith(".txt") else json.load(open(sys.argv[1]))
p = subprocess.Popen([LIB + "/llama-server", "-m", MODEL, "--ctx-size", CTX, "--host", "127.0.0.1", "--port", str(PORT), "--parallel", "1", "--fit", "on", "--reasoning", "off"],
                     env=dict(os.environ, LD_LIBRARY_PATH=LIB), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok": break
        except Exception: pass
        time.sleep(1)
    if ids is None:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/tokenize", data=json.dumps({"content": open(sys.argv[1]).read(), "add_special": True}).encode(), headers={"Content-Type": "application/json"})
        ids = json.load(urllib.request.urlopen(req, timeout=600))["tokens"]
    out = []
    for n in range(START, len(ids) + 1):
        r = post({"prompt": ids[:n], "n_predict": 1, "n_probs": 5, "temperature": 0, "cache_prompt": True, "samplers": ["top_k"], "top_k": 1})
        top = r["completion_probabilities"][0]["top_logprobs"] if "top_logprobs" in r["completion_probabilities"][0] else r["completion_probabilities"][0]["probs"]
        out.append([[x.get("id"), x.get("logprob", x.get("prob"))] for x in top])
    json.dump(out if START == 1 else {"from": START, "ids": ids, "top": out}, open(sys.argv[2], "w"))
    print("wrote", len(out))
finally:
    p.terminate(); p.wait()
