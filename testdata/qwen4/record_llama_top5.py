import json, subprocess, time, urllib.request, os, sys
LIB = os.path.expanduser("~/.local/lib/llama-qwen4-v1.1.1")
MODEL = "/mnt/data/llm_models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
PORT = 18112
ids = json.load(open(sys.argv[1]))
p = subprocess.Popen([LIB + "/llama-server", "-m", MODEL, "--ctx-size", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--parallel", "1", "--fit", "on", "--reasoning", "off"],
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
    out = []
    for n in range(1, len(ids) + 1):
        r = post({"prompt": ids[:n], "n_predict": 1, "n_probs": 5, "temperature": 0, "cache_prompt": True, "samplers": ["top_k"], "top_k": 1})
        top = r["completion_probabilities"][0]["top_logprobs"] if "top_logprobs" in r["completion_probabilities"][0] else r["completion_probabilities"][0]["probs"]
        out.append([[x.get("id"), x.get("logprob", x.get("prob"))] for x in top])
    json.dump(out, open(sys.argv[2], "w"))
    print("wrote", len(out))
finally:
    p.terminate(); p.wait()
