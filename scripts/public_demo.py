"""Put the model online from this laptop: local Flask server + free Cloudflare quick tunnel (no account, no card).

Usage:  python scripts/public_demo.py            # start server + tunnel, write the link into config.js, push it
        python scripts/public_demo.py --no_push  # same, but do not commit/push config.js

Why: free Hugging Face Docker Spaces now need a PRO plan, so the model runs on the laptop and Cloudflare gives it
a public https address (https://<random>.trycloudflare.com). The address changes every time the tunnel starts, so
this script writes it into app/static/config.js and pushes that one file; Vercel then redeploys the website
(~30 s) and the website calls the new address. The link works only while this window stays open.
Needs tools/cloudflared.exe (https://github.com/cloudflare/cloudflared/releases, cloudflared-windows-amd64.exe).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 5000
CLOUDFLARED = ROOT / "tools" / "cloudflared.exe"
CONFIG = ROOT / "app" / "static" / "config.js"
LINKS = ROOT / "docs" / "links.json"


def wait_for_server(url, timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def write_config(api):
    text = CONFIG.read_text(encoding="utf8")
    text = re.sub(r'^window\.SPACE_URL = ".*";$', f'window.SPACE_URL = "{api}";', text, flags=re.M)
    CONFIG.write_text(text, encoding="utf8")
    links = json.loads(LINKS.read_text(encoding="utf8")) if LINKS.exists() else {}
    links["api"] = api
    LINKS.write_text(json.dumps(links, indent=2) + "\n", encoding="utf8")


def push_config():
    files = [str(CONFIG.relative_to(ROOT)), str(LINKS.relative_to(ROOT))]
    subprocess.run(["git", "add", *files], cwd=ROOT, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        print("config.js already has this address.")
        return
    subprocess.run(["git", "commit", "-m", "Point the website at the current model API address", "--", *files],
                   cwd=ROOT, check=True)
    r = subprocess.run(["git", "push"], cwd=ROOT)
    print("Pushed: Vercel redeploys the website in ~30 s." if r.returncode == 0 else
          "git push failed: push config.js yourself, or use the trycloudflare link directly.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_push", action="store_true")
    args = ap.parse_args()
    if not CLOUDFLARED.exists():
        raise SystemExit(f"{CLOUDFLARED} not found (download cloudflared-windows-amd64.exe and rename it).")

    env = dict(os.environ, PYTHONIOENCODING="utf8", HF_HUB_OFFLINE="1", PORT=str(PORT))
    print("1/3 Starting the model server (about 10-20 s) ...")
    server = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py")], cwd=ROOT, env=env)
    tunnel = None
    try:
        if not wait_for_server(f"http://127.0.0.1:{PORT}/api/info"):
            raise SystemExit("The server did not start; see the messages above.")

        print("2/3 Opening the Cloudflare tunnel ...")
        tunnel = subprocess.Popen([str(CLOUDFLARED), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8")
        api = None
        for line in tunnel.stdout:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                api = m.group(0)
                break
        if not api:
            raise SystemExit("Cloudflare did not give an address (check the internet connection).")
        if not wait_for_server(f"{api}/api/info", timeout=90):
            print("Warning: the public address does not answer yet; it usually works within a minute.")

        print("3/3 Writing the address into app/static/config.js ...")
        write_config(api)
        if not args.no_push:
            push_config()

        site = json.loads(LINKS.read_text(encoding="utf8")).get("website") or "(Vercel link)"
        print("\n" + "=" * 70)
        print(f"  Website (Vercel):        {site}")
        print(f"  Same website + model:    {api}")
        print(f"  Model API check:         {api}/api/info")
        print("  Keep this window open. Closing it (or Ctrl+C) takes the model offline.")
        print("=" * 70 + "\n")
        for _ in tunnel.stdout:  # keep reading so the tunnel's output pipe never fills up
            pass
    except KeyboardInterrupt:
        pass
    finally:
        for p in (tunnel, server):
            if p and p.poll() is None:
                p.terminate()
        print("Stopped.")


if __name__ == "__main__":
    main()
