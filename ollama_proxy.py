

from flask import Flask, request, jsonify, Response
import requests
import json
import base64
import sys
sys.path.append(r"/home/olj3kor/praveen/Vector_Less/glm_pageindex")

# from project_paths import OLLAMA_MODEL as MODEL
from project_paths import OLLAMA_MODEL as MODEL, ENABLE_THINKING, API_KEY

app = Flask(__name__)

# ─────────────────────────────────────────────
# ✅ CHANGE ONLY THIS VALUE
# ─────────────────────────────────────────────
API_KEY = API_KEY
# MODEL is driven by OLLAMA_MODEL in project_paths.py
# ─────────────────────────────────────────────

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
STREAM = True


def read_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


@app.route("/api/tags", methods=["GET"])
def tags():
    return jsonify({
        "models": [
            {"name": "llama3.1:latest"}
        ]
    })


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    data = request.json

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": data.get("messages", []),
        "max_tokens": 16384,
        "temperature": 0.0,
        # "top_p": 0.95,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
    }

    res = requests.post(INVOKE_URL, headers=headers, json=payload)
    res_json = res.json()

    print("NVIDIA RAW RESPONSE:", res_json)

    if "choices" not in res_json or not res_json["choices"]:
        return jsonify({
            "choices": [
                {
                    "message": {
                        "content": "ERROR: Empty response from NVIDIA"
                    }
                }
            ]
        })

    content = res_json["choices"][0]["message"].get("content", "")

    return jsonify({
        "choices": [
            {
                "message": {
                    "content": content
                }
            }
        ]
    })


@app.route("/api/generate", methods=["POST"])
def generate():
    data = request.json
    prompt = data.get("prompt", "")

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Accept": "text/event-stream" if STREAM else "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16384,
        "temperature": 0.60,
        "top_p": 0.95,
        "stream": STREAM,
        "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
    }

    response = requests.post(INVOKE_URL, headers=headers, json=payload, stream=STREAM)

    if STREAM:
        def generate_stream():
            for line in response.iter_lines():
                if line:
                    decoded = line.decode("utf-8").replace("data: ", "")
                    if decoded == "[DONE]":
                        break
                    try:
                        chunk = json.loads(decoded)
                        content = chunk["choices"][0]["delta"].get("content", "")
                        yield json.dumps({"response": content}) + "\n"
                    except:
                        continue

        return Response(generate_stream(), mimetype="application/json")

    else:
        res_json = response.json()
        output = res_json["choices"][0]["message"]["content"]
        return jsonify({"response": output})


if __name__ == "__main__":
    app.run(port=11435)