// Where the model API runs.
//  - On the laptop (python app/server.py) the page and the model are on the same server, so API_BASE is "".
//  - On Vercel the site is static, so it calls our model on the free Hugging Face Space.
//    scripts/deploy_space.py writes the Space address below.
window.SPACE_URL = "";
window.API_BASE = location.hostname.endsWith(".vercel.app") ? window.SPACE_URL : "";
