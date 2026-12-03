// Where the model API runs.
//  - On the laptop (python app/server.py) the page and the model are on the same server, so API_BASE is "".
//  - On Vercel the site is static, so it calls our model server through its public Cloudflare https address.
//    scripts/public_demo.py (start_public_demo.bat) writes that address below every time it starts.
window.SPACE_URL = "https://sofa-revealed-protecting-wanted.trycloudflare.com";
window.API_BASE = location.hostname.endsWith(".vercel.app") ? window.SPACE_URL : "";
