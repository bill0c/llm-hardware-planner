# Deploying the dashboard to GitHub Pages

The dashboard is a self-contained static page — GitHub Pages just serves the file
and every visitor's browser runs the calculations locally. Free, no server, no
login for visitors. This repo already contains the workflow that builds and
deploys automatically (`.github/workflows/deploy.yml`), so setup is a few clicks.

## One-time setup

1. **Create a GitHub account** (if you don't have one): https://github.com/signup — free.

2. **Create a new repository.** Top-right `+` → *New repository*. Name it e.g.
   `llm-hardware-planner`. Public is fine (nothing secret here). Don't add a
   README — you already have one. Create it.

3. **Push this project** to that repo. From inside the `llm-hardware-planner`
   folder on your machine:

   ```bash
   git init
   git add .
   git commit -m "LLM hardware planner"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/llm-hardware-planner.git
   git push -u origin main
   ```

4. **Turn on Pages with GitHub Actions.** In the repo: *Settings* → *Pages* →
   under **Build and deployment**, set **Source** to **GitHub Actions**. That's it —
   no branch to pick.

5. Go to the **Actions** tab and watch the "Build & deploy dashboard" run finish
   (~1 minute). When it's green, your public URL appears in *Settings → Pages* and
   in the deploy job's summary:

   ```
   https://<YOUR_USERNAME>.github.io/llm-hardware-planner/
   ```

Share that link — anyone can open it, no account needed.

## Updating later

You never edit `dashboard.html` by hand. Change the data, commit, push:

```bash
# edit data/models.json / data/gpus.json / data/benchmarks.json
python cli.py calibrate --write   # optional: refresh data/calibration.json
git add -A && git commit -m "update catalog" && git push
```

The Action rebuilds `dashboard.html` and redeploys automatically in ~1 minute.

## Preview locally before pushing

```bash
python build_dashboard.py
python -m http.server -d . 8000   # then open http://localhost:8000/dashboard.html
```

## Notes / limits

- **Public by default.** Anyone with the link can view. GitHub Pages has no
  built-in access control on free/personal plans — if you need "only certain
  people can see it," that's the FastAPI-backend path instead (auth + a host like
  Cloud Run / Render).
- **No runtime data changes.** Visitors can't upload benchmarks or edit catalogs;
  the data is baked in at build time. That's by design for the static path.
- **Custom domain** (optional): *Settings → Pages → Custom domain* if you own one.
- Alternatives to GitHub Pages with the same "drag a static file" model: Netlify,
  Vercel, Cloudflare Pages.
