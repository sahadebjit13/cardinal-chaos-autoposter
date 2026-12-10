# Gaming News → AI Agent → Instagram Autoposter

A 100% free, zero-server, hands-free pipeline that monitors gaming news RSS feeds, uses **Gemini AI** to pick breaking stories and write viral captions/carousel slides, renders **1080×1350 branded news cards & carousels**, and publishes directly to Instagram via the official **Meta Instagram Graph API** — running 24/7 on **GitHub Actions** without your PC turned on.

---

## How the Workflow Works

```text
GitHub Actions Cron (every 30 mins)
   │
   ▼
1. News Monitor (src/news_fetcher.py)
   Polls IGN, PC Gamer, Eurogamer, Gematsu, GameSpot, Push Square, Nintendo Life
   │
   ▼
2. Deduplication & Rate Limiter (src/state_manager.py)
   Skips already-covered URLs & similar headlines; enforces daily cap & cooldown
   │
   ▼
3. Gemini AI Agents (src/agent.py)
   • Editor Agent: selects the single strongest breaking story (skips guides/deals)
   • Strategist Agent: chooses single card vs. multi-slide carousel + writes copy
   │
   ▼
4. Visual Renderer (src/renderer.py)
   Generates 1080×1350 JPEG cover card + carousel slides with brand colors & fonts
   │
   ▼
5. Public Host + Official Meta Graph API (src/uploader.py + src/instagram.py)
   Uploads JPEGs to Cloudinary (or ImgBB) → Publishes via Instagram Graph API
   │
   ▼
6. State Commit (.github/workflows/autopost.yml)
   Commits updated data/state.json back to the repo automatically
```

---

## Free Setup Guide (Zero Server / No PC Needed)

### 1. Push This Project to a GitHub Repository
Create a **private** or **public** GitHub repository and push this folder to it.
> GitHub Actions gives **2,000 free minutes/month** on private repos (and unlimited on public repos). At ~25 seconds per run every 30 minutes, this workflow uses ~600 minutes/month — comfortably within the free tier.

### 2. Get Your Free Gemini API Key
1. Go to [Google AI Studio](https://aistudio.google.com/).
2. Create an API key (free tier supports `gemini-3.5-flash-lite`).
3. Save it as `GEMINI_API_KEY`.

### 3. Get a Free Public Image Host Key (Required by Meta Graph API)
Instagram's Graph API fetches images from a public HTTPS URL. Choose **one** free option:
- **Option A — Cloudinary (Recommended, 25GB/month free):**
  1. Sign up at [Cloudinary](https://cloudinary.com/).
  2. Copy `Cloud Name`, `API Key`, and `API Secret` from your Dashboard.
  3. Set `IMAGE_HOST=cloudinary`.
- **Option B — ImgBB (Simplest 1-key option):**
  1. Sign up at [api.imgbb.com](https://api.imgbb.com/) and generate an API key.
  2. Set `IMAGE_HOST=imgbb` and `IMGBB_API_KEY`.

### 4. Connect Your Instagram Account (Official Meta Graph API)
Meta's official API is free and ban-safe, with two prerequisites:
1. Convert your Instagram account to **Professional → Business or Creator** (free in IG app settings).
2. Link that Instagram account to a **Facebook Page** you admin.
3. In [Meta for Developers](https://developers.facebook.com/):
   - Create an app → Add **Instagram** / **Facebook Login for Business** permissions:
     - `instagram_basic`
     - `instagram_content_publish`
     - `pages_show_list`
     - `pages_read_engagement`
   - Use **Graph API Explorer** to generate a **Long-Lived User/Page Access Token** (lasts 60 days, or use a System User token from Meta Business Suite so it never expires).
   - Fetch your `IG_USER_ID` by querying `GET /me/accounts` → `GET /{page-id}?fields=instagram_business_account`.

### 5. Add GitHub Repository Secrets
In your GitHub repo: **Settings → Secrets and variables → Actions → New repository secret**, add:

| Secret Name | Value |
|---|---|
| `GEMINI_API_KEY` | Your Google AI Studio key |
| `IG_USER_ID` | Your Instagram Business/Creator User ID |
| `IG_ACCESS_TOKEN` | Your Meta Graph API access token |
| `IMAGE_HOST` | `cloudinary` (or `imgbb`) |
| `CLOUDINARY_CLOUD_NAME` | Your Cloudinary cloud name (if using Cloudinary) |
| `CLOUDINARY_API_KEY` | Your Cloudinary API key (if using Cloudinary) |
| `CLOUDINARY_API_SECRET` | Your Cloudinary API secret (if using Cloudinary) |
| `IMGBB_API_KEY` | Your ImgBB key (only if `IMAGE_HOST=imgbb`) |
| `YOUTUBE_WEBHOOK_URL` | *(Optional)* Make/Zapier webhook URL for Public YouTube Shorts |
| `YOUTUBE_CLIENT_ID` | *(Optional)* Google OAuth Client ID for Direct YouTube API v3 |
| `YOUTUBE_CLIENT_SECRET` | *(Optional)* Google OAuth Client Secret for Direct YouTube API v3 |
| `YOUTUBE_REFRESH_TOKEN` | *(Optional)* Refresh token from `python -m src.youtube --auth` |

### 6. Optional: Cross-Post to YouTube Shorts
Because every generated Reel is already `1080×1920` (9:16), the pipeline automatically cross-posts to YouTube Shorts whenever either option below is configured:
- **Option A — Make / Zapier Webhook (Recommended, Public Shorts Immediately):**
  1. Create a free scenario/Zap: **Custom Webhook trigger** → **HTTP Get a file** (`video_url`) → **YouTube: Upload a Video** (Title: `title`, Description: `description`, Tags: `tags`, Privacy: `public`).
  2. Add the webhook URL as `YOUTUBE_WEBHOOK_URL` in GitHub Secrets.
- **Option B — Direct YouTube Data API v3 (`youtube.mode: "direct"` or `"auto"`):**
  1. In [Google Cloud Console](https://console.cloud.google.com/), enable **YouTube Data API v3** and create a **Desktop app** OAuth Client ID.
  2. Set OAuth consent screen to **In Production** (so the refresh token does not expire after 7 days) and run `python -m src.youtube --auth` locally to generate `YOUTUBE_REFRESH_TOKEN`.
  3. *(Note: Google locks direct `videos.insert` uploads to **Private** until your Google Cloud project completes YouTube's free API Services Compliance Audit.)*

### 7. Customize Your Brand & Feeds
Edit [config/settings.yaml](config/settings.yaml) to set:
- `brand.name`, `brand.handle`, `brand.accent_color`, `brand.cta_footer`
- `posting.max_posts_per_day`, `posting.min_hours_between_posts`, `posting.preferred_format` (`auto`, `single`, or `carousel`)
- `feeds`: enable, disable, or add any gaming RSS feed URLs.

---

## Testing Locally (Optional)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Run unit tests
pytest -v

# 2. Dry-run with live RSS feeds + offline mock copy (renders JPEGs into output/)
python -m src.main --dry-run --mock-ai --force

# 3. Dry-run with real Gemini AI (requires GEMINI_API_KEY in .env)
python -m src.main --dry-run --force
```

You can also trigger a **Dry Run** directly from the **GitHub Actions** tab (`Run workflow` → check `dry_run`), then download the `rendered-post-preview` zip artifact to inspect your slides before turning on live posting!
