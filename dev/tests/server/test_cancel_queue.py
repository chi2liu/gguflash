# Client disconnect mid-stream (engine must cancel and become idle) and two concurrent requests (queued FIFO, both complete).
import json, socket, sys, threading, time, urllib.request
base = sys.argv[1]; host, port = base.replace("http://", "").split(":")
def post(body, timeout=120):
    r = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=timeout))
# 1. open a streaming request, read a few chunks, hang up
body = json.dumps({"messages": [{"role": "user", "content": "Write a long essay about the history of computing."}], "max_tokens": 2000, "stream": True, "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}).encode()
s = socket.create_connection((host, int(port))); s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
got = b""
while got.count(b"data:") < 6: got += s.recv(4096)
t0 = time.time(); s.close()
d = post({"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 5, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
print("after hang-up, next request answered in %.2fs:" % (time.time() - t0), repr(d["choices"][0]["message"]["content"]))
# 2. two concurrent requests
res = {}
def go(k, q):
    t = time.time(); d = post({"messages": [{"role": "user", "content": q}], "max_tokens": 120, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}); res[k] = (time.time() - t, d["usage"]["completion_tokens"], d["choices"][0]["message"]["content"][:50])
th = [threading.Thread(target=go, args=(i, q)) for i, q in enumerate(["Name three colors.", "Name three animals."])]
[t.start() for t in th]; [t.join() for t in th]
for k in sorted(res): print("concurrent", k, "latency %.2fs" % res[k][0], res[k][1], "tok", repr(res[k][2]))
