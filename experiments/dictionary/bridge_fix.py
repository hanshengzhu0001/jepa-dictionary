"""E030: finish the video downloads: compare every file with its size on the server, fetch the missing or broken ones again (HTTP/1.1, 3 at a time)."""
import os, re, subprocess; from concurrent.futures import ThreadPoolExecutor
O = os.path.expanduser("~/jepa_data/bridge"); L = re.findall(r'url = "(.*)"\noutput = "(.*)"', open(f"{O}/get.txt").read())
def one(q):
    u, p = q; h = subprocess.run(["curl", "-sIL", "--http1.1", "-m", "60", u], capture_output=True, text=True).stdout; n = [int(x) for x in re.findall(r"(?im)^content-length: *(\d+)", h)]; n = max(n) if n else -1
    for _ in range(4):
        if os.path.exists(p) and os.path.getsize(p) == n: return "ok"
        subprocess.run(["curl", "-sSLf", "--http1.1", "--retry", "5", "--retry-all-errors", "-o", p + ".new", u]); os.path.exists(p + ".new") and os.replace(p + ".new", p)
    return f"BAD {p} {os.path.getsize(p) if os.path.exists(p) else None} of {n}"
with ThreadPoolExecutor(3) as t: r = list(t.map(one, L))
print("files", len(r), "good", r.count("ok"), [x for x in r if x != "ok"]); print("DOWNLOAD", "DONE" if r.count("ok") == len(L) == 39 else "FAILED sizes", flush=True)
