"""Records what llama.cpp says of a picture, token by token, for
qwen4/vision_test.go. Beside record_llama_top5.py, whose build it uses.

record_llama_vision.py PICTURE OUT [TEXT_FILE CHARS]

With a text file, its first CHARS characters come before the picture, which is
how the prompt passes the 2051 positions an attention reads whole.
"""
import base64, json, os, subprocess, sys, time, urllib.request
LIB = os.path.expanduser("~/.local/lib/llama-qwen4-v1.1.1")
DIR = "/mnt/data/llm_models/Qwen4-35B-A3B/"
PORT = 18112
before = open(sys.argv[3]).read()[:int(sys.argv[4])] + "\n" if len(sys.argv) > 3 else ""
question = "Describe this picture in detail: every shape, its colour and where it is."
prompt = "<|im_start|>user\n" + before + "<__media__>" + question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p = subprocess.Popen([LIB + "/llama-server", "-m", DIR + "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", "--mmproj", DIR + "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                      "--ctx-size", "8192", "--host", "127.0.0.1", "--port", str(PORT), "--parallel", "1", "--fit", "on"],
                     env=dict(os.environ, LD_LIBRARY_PATH=LIB, LLAMA_MEDIA_MARKER="<__media__>"), stdout=open("/dev/null", "w"), stderr=open(os.environ.get("LLAMA_LOG", "/dev/null"), "w"))
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok": break
        except Exception: pass
        if p.poll() is not None: sys.exit("llama-server stopped")
        time.sleep(1)
    body = {"prompt": {"prompt_string": prompt, "multimodal_data": [base64.b64encode(open(sys.argv[1], "rb").read()).decode()]},
            "n_predict": 48, "n_probs": 5, "temperature": 0, "samplers": ["top_k"], "top_k": 1}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    top = [[[x["id"], x["logprob"]] for x in t["top_logprobs"]] for t in r["completion_probabilities"]]
    json.dump({"picture": "/".join(os.path.abspath(sys.argv[1]).split("/")[-2:]), "before": before, "question": question, "tokens": r["tokens_evaluated"], "text": r["content"],
               "ids": [t["id"] for t in r["completion_probabilities"]], "top": top}, open(sys.argv[2], "w"))
    print(r["tokens_evaluated"], r["content"])
finally:
    p.terminate(); p.wait()
