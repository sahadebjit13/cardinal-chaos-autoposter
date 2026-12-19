"""Unit tests for the Gaming News -> Instagram autoposter pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from google.genai import errors as genai_errors

from src.agent import (
    CarouselSlide,
    GamingNewsAgent,
    PostPackage,
    ReelBeat,
    _find_entity_image_from_text,
    choose_next_series_format,
)
from src.analytics import sync_analytics
from src.broll_extractor import detect_vertical_gameplay_bounds, frame_has_caption_bar
from src.config import AIConfig, BrandConfig, FeedConfig, InstagramConfig, PostingConfig, ReelConfig, YouTubeConfig, load_settings
from src.instagram import InstagramPublisher
from src.longform_recap import THUMB_H, THUMB_W, render_weekly_thumbnail
from src.news_fetcher import (
    NewsArticle,
    _is_usable_article_image,
    _search_liquipedia_image,
    _search_valorant_image,
    _search_wikipedia_image,
    _steam_title_matches,
    fetch_article_details,
    fetch_recent_news,
    resolve_article_url,
    search_feature_image,
)
from src.reel_maker import (
    REEL_H,
    REEL_W,
    ReelMaker,
    build_synced_ass_subtitles,
    choose_next_layout_mode,
    pick_beat_split_points,
    select_broll_clips,
)
from src.renderer import CANVAS_H, CANVAS_W, PostRenderer
from src.state_manager import StateManager, normalize_url, title_similarity
from src.youtube import YouTubePublisher, build_youtube_metadata


def test_url_normalization_and_title_similarity():
    u1 = "https://www.ign.com/articles/gta-6-trailer-2/?utm_source=rss&ref=home"
    u2 = "https://www.ign.com/articles/gta-6-trailer-2"
    assert normalize_url(u1) == normalize_url(u2)

    sim = title_similarity(
        "Grand Theft Auto 6 Release Date Confirmed for Fall 2026",
        "GTA 6 Release Date Confirmed for Fall 2026 by Rockstar",
    )
    assert sim > 0.4


def test_state_manager_dedup_and_rate_limits(tmp_path: Path):
    state_path = tmp_path / "state.json"
    state = StateManager.load(state_path)
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    allowed, _ = state.can_post_now(max_posts_per_day=4, min_hours_between_posts=2.0, now=now)
    assert allowed

    state.record_post(
        url="https://example.com/news/elden-ring-dlc?utm_source=rss",
        title="Elden Ring Nightreign Expansion Launches This Month",
        source="IGN",
        post_format="carousel",
        instagram_media_id="12345",
        now=now,
    )
    state.save()

    reloaded = StateManager.load(state_path)
    assert reloaded.is_duplicate("https://example.com/news/elden-ring-dlc", "Different Title")
    assert reloaded.is_duplicate(
        "https://other-outlet.com/elden-ring-expansion",
        "Elden Ring Nightreign Expansion Launches This Month!",
    )

    allowed_soon, reason = reloaded.can_post_now(
        max_posts_per_day=4,
        min_hours_between_posts=2.0,
        now=now + timedelta(minutes=30),
    )
    assert not allowed_soon
    assert "Cooldown" in reason

    allowed_later, _ = reloaded.can_post_now(
        max_posts_per_day=4,
        min_hours_between_posts=2.0,
        now=now + timedelta(hours=3),
    )
    assert allowed_later


def test_fetch_recent_news_parses_rss(monkeypatch):
    sample_rss = b"""<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/">
      <channel>
        <title>Test Gaming Feed</title>
        <item>
          <title>Witcher 4 Gameplay Reveal Announced</title>
          <link>https://example.com/witcher-4</link>
          <description>&lt;p&gt;CD Projekt Red showed a new trailer.&lt;/p&gt;</description>
          <media:content url="https://example.com/witcher4.jpg" medium="image" />
        </item>
      </channel>
    </rss>"""

    mock_resp = MagicMock()
    mock_resp.content = sample_rss
    mock_resp.raise_for_status = MagicMock()

    monkeypatch.setattr("src.news_fetcher.requests.get", lambda *a, **kw: mock_resp)
    articles = fetch_recent_news([FeedConfig(name="TestIGN", url="https://example.com/rss")], lookback_hours=24)

    assert len(articles) == 1
    assert articles[0].title == "Witcher 4 Gameplay Reveal Announced"
    assert articles[0].image_url == "https://example.com/witcher4.jpg"
    assert "CD Projekt Red" in articles[0].summary


def test_renderer_generates_single_and_carousel_jpegs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("src.renderer._download_hero_image", lambda url, referer_url=None: None)

    article = NewsArticle(
        title="Half-Life 3 Officially Revealed by Valve",
        url="https://example.com/hl3",
        source="PC Gamer",
        published_at=datetime.now(timezone.utc),
        summary="Valve surprises fans with a full reveal trailer.",
    )
    pkg = PostPackage(
        article=article,
        post_format="carousel",
        category_tag="BREAKING",
        headline="Valve Officially Reveals Half-Life 3 With Gameplay Trailer",
        subheadline="A 20-year wait ends with a surprise showcase and 2027 release window.",
        slides=[
            CarouselSlide(title="The Surprise Reveal", body="Valve debuted a 4-minute gameplay trailer powered by Source 2."),
            CarouselSlide(title="Release Window", body="Launching on Steam with full Steam Deck support next year."),
        ],
        caption="It is finally happening.",
        hashtags=["#HalfLife3", "#Valve", "#GamingNews"],
    )

    renderer = PostRenderer(BrandConfig())
    files = renderer.render_post(pkg, tmp_path / "carousel", slug="test")
    assert len(files) == 3
    for f in files:
        assert f.exists()
        with Image.open(f) as img:
            assert img.size == (CANVAS_W, CANVAS_H)
            assert img.format == "JPEG"

    pkg.post_format = "single"
    pkg.slides = []
    single_files = renderer.render_post(pkg, tmp_path / "single", slug="single")
    assert len(single_files) == 1


def test_instagram_publisher_single_and_carousel():
    pub = InstagramPublisher(
        config=InstagramConfig(container_poll_interval_sec=0, container_poll_timeout_sec=5),
        ig_user_id="17841400000000",
        access_token="EAAtest_token",
    )
    assert pub.base_url == "https://graph.facebook.com/v21.0"

    ig_login_pub = InstagramPublisher(
        config=InstagramConfig(container_poll_interval_sec=0, container_poll_timeout_sec=5),
        ig_user_id="17841400000000",
        access_token="IGAAtest_token",
    )
    assert ig_login_pub.base_url == "https://graph.instagram.com/v21.0"

    with patch.object(pub, "_post") as mock_post, patch.object(pub, "_get") as mock_get:
        mock_post.side_effect = [
            {"id": "container_1"},
            {"id": "published_single_99"},
        ]
        mock_get.return_value = {"status_code": "FINISHED"}

        media_id = pub.publish(["https://cdn.example.com/1.jpg"], "Hello gamers!")
        assert media_id == "published_single_99"
        assert mock_post.call_count == 2

    with patch.object(pub, "_post") as mock_post, patch.object(pub, "_get") as mock_get:
        mock_post.side_effect = [
            {"id": "child_1"},
            {"id": "child_2"},
            {"id": "carousel_parent"},
            {"id": "published_carousel_77"},
        ]
        mock_get.return_value = {"status_code": "FINISHED"}

        media_id = pub.publish(
            ["https://cdn.example.com/1.jpg", "https://cdn.example.com/2.jpg"],
            "Swipe for more!",
        )
        assert media_id == "published_carousel_77"
        assert mock_post.call_count == 4


def test_settings_yaml_loads_cleanly():
    settings = load_settings(Path("config/settings.yaml"))
    assert settings.brand.handle == "@cardinalchaos.gg"
    assert len(settings.feeds) >= 5


def test_agent_falls_back_on_503(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test_key")
    agent = GamingNewsAgent(AIConfig(model="gemini-3.5-flash-lite"), BrandConfig(), PostingConfig())

    calls: list[str] = []

    def fake_generate_content(*, model, contents, config):
        calls.append(model)
        if model == "gemini-3.5-flash-lite":
            raise genai_errors.ServerError(503, {"error": {"code": 503, "message": "busy"}}, None)
        resp = MagicMock()
        resp.text = '{"selected_index": 0, "reason": "ok"}'
        return resp

    monkeypatch.setattr(agent.client.models, "generate_content", fake_generate_content)
    res = agent._call_json("hello")
    assert res == {"selected_index": 0, "reason": "ok"}
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.5-flash"]


def test_fetch_article_details_extracts_feature_images(monkeypatch):
    html = """
    <html><body>
      <article>
        <p>First real paragraph describing the huge new combat overhaul coming this fall.</p>
        <img src="https://cdn.example.com/hero.jpg" alt="Hero cover" />
        <figure>
          <img data-src="https://cdn.example.com/combat-ui.jpg" alt="New tactical combat wheel" />
          <figcaption>Redesigned tactical combat UI</figcaption>
        </figure>
        <img src="https://cdn.example.com/site-logo.png" alt="Logo" />
        <img src="/assets/icon.svg" alt="Icon" />
      </article>
    </body></html>
    """
    mock_resp = MagicMock()
    mock_resp.text = html
    mock_resp.raise_for_status = MagicMock()
    monkeypatch.setattr("src.news_fetcher.requests.get", lambda *a, **kw: mock_resp)

    details = fetch_article_details(
        "https://cdn.example.com/news/post-1",
        hero_image_url="https://cdn.example.com/hero.jpg?w=1200",
    )
    assert "combat overhaul" in details.text
    assert len(details.images) == 1
    assert details.images[0].url == "https://cdn.example.com/combat-ui.jpg"
    assert "tactical combat" in details.images[0].caption.lower()


def test_renderer_renders_carousel_slide_with_context_image(tmp_path: Path, monkeypatch):
    fake_photo = Image.new("RGB", (800, 450), color=(45, 110, 210))

    def fake_download(url, referer_url=None):
        if url == "https://cdn.example.com/feature.jpg":
            return fake_photo
        return None

    monkeypatch.setattr("src.renderer._download_hero_image", fake_download)

    article = NewsArticle(
        title="New RPG Update Adds Co-op Mode",
        url="https://example.com/rpg-coop",
        source="IGN",
        published_at=datetime.now(timezone.utc),
        summary="Co-op mode detailed.",
    )
    pkg = PostPackage(
        article=article,
        post_format="carousel",
        category_tag="PATCH NOTES",
        headline="Major RPG Update Adds Seamless Four-Player Co-op",
        subheadline="Drop-in co-op and combat tweaks arrive free this week.",
        slides=[
            CarouselSlide(
                title="Seamless Co-op Mode",
                body="Up to four friends can join your campaign with scaled loot and cross-play support.",
                image_url="https://cdn.example.com/feature.jpg",
            ),
            CarouselSlide(
                title="Balance Overhaul",
                body="Every weapon tree received tuning changes alongside faster loading times on console.",
                image_url=None,
            ),
        ],
        caption="Ready to squad up?",
        hashtags=["#GamingNews"],
    )

    files = PostRenderer(BrandConfig()).render_post(pkg, tmp_path / "visual_carousel")
    assert len(files) == 3
    for f in files:
        with Image.open(f) as img:
            assert img.size == (CANVAS_W, CANVAS_H)
            assert img.format == "JPEG"


def test_steam_title_matches_prevents_wrong_sequel():
    assert _steam_title_matches("Baldur's Gate 3", "Baldur's Gate 3")
    assert not _steam_title_matches("GTA 6", "Grand Theft Auto: Vice City - The Definitive Edition")


def test_instagram_publisher_trial_reel():
    pub = InstagramPublisher(
        config=InstagramConfig(container_poll_interval_sec=0, container_poll_timeout_sec=5),
        ig_user_id="17841400000000",
        access_token="EAAtest_token",
    )
    with patch.object(pub, "_post") as mock_post, patch.object(pub, "_get") as mock_get:
        mock_post.side_effect = [
            {"id": "reel_container_1"},
            {"id": "published_trial_reel_55"},
        ]
        mock_get.return_value = {"status_code": "FINISHED"}

        media_id = pub.publish_reel(
            "https://res.cloudinary.com/demo/video/upload/clip.mp4",
            "Valorant edit!",
            trial_strategy="MANUAL",
        )
        assert media_id == "published_trial_reel_55"
        first_call_payload = mock_post.call_args_list[0].args[1]
        assert first_call_payload["media_type"] == "REELS"
        assert "MANUAL" in first_call_payload["trial_params"]


def test_valorant_visual_lookup_matches_agent_and_skips_generic_maps(monkeypatch):
    def fake_endpoint(ep: str):
        if "agents" in ep:
            return [
                {"displayName": "Clove", "fullPortrait": "https://media.valorant-api.com/clove.png"},
                {"displayName": "Omen", "fullPortrait": "https://media.valorant-api.com/omen.png"},
            ]
        if "playercards" in ep:
            return [
                {
                    "displayName": "Clove Mastery Card",
                    "largeArt": "https://media.valorant-api.com/clove_card_large.png",
                    "wideArt": "https://media.valorant-api.com/clove_card_wide.png",
                }
            ]
        if "maps" in ep:
            return [{"displayName": "Ascent", "splash": "https://media.valorant-api.com/ascent.png"}]
        return []

    monkeypatch.setattr("src.news_fetcher._get_valorant_endpoint", fake_endpoint)
    first = _search_valorant_image("Clove smoke nerf controversy")
    assert first == "https://media.valorant-api.com/clove.png"
    second = _search_valorant_image("Clove nerf", exclude_urls={first})
    assert second == "https://media.valorant-api.com/clove_card_large.png"
    # Word boundaries prevent false agent hits ("moment" != "Omen") and generic "Valorant VCT" must not return Ascent
    assert _search_valorant_image("A massive moment for TenZ") is None
    assert _search_valorant_image("Valorant VCT roster drama") is None

    # Map lookup cycles splash -> stylizedBackgroundImage so Pearl/Sunset don't fall back to Wikipedia pearls/sunsets
    monkeypatch.setattr(
        "src.news_fetcher._get_valorant_endpoint",
        lambda ep: (
            [
                {
                    "displayName": "Pearl",
                    "splash": "https://media.valorant-api.com/maps/pearl/splash.png",
                    "stylizedBackgroundImage": "https://media.valorant-api.com/maps/pearl/stylized.png",
                }
            ]
            if ep == "maps"
            else []
        ),
    )
    monkeypatch.setattr("src.news_fetcher._search_liquipedia_image", lambda *a, **kw: None)
    p1 = search_feature_image("Pearl", allow_steam=False)
    p2 = search_feature_image("Pearl", exclude_urls={p1}, allow_steam=False)
    assert p1 == "https://media.valorant-api.com/maps/pearl/splash.png"
    assert p2 == "https://media.valorant-api.com/maps/pearl/stylized.png"

    # Tiny sidebar thumbnails are filtered, and non-gaming Wikipedia results are blocked
    assert not _is_usable_article_image("https://site.com/wp-content/uploads/other-150x84.webp")
    assert _is_usable_article_image("https://site.com/wp-content/uploads/pearl-1068x601.webp")
    with patch("src.news_fetcher.requests.get") as mock_get:
        mock_get.return_value = MagicMock(
            json=lambda: {
                "query": {
                    "pages": {
                        "1": {
                            "index": 1,
                            "title": "Attack on Pearl Harbor",
                            "extract": "Military strike by the Imperial Japanese Navy in 1941.",
                            "thumbnail": {"source": "https://upload.wikimedia.org/pearl_harbor.jpg"},
                        }
                    }
                }
            },
            raise_for_status=MagicMock(),
        )
        assert _search_wikipedia_image("Pearl Harbor", require_gaming=True) is None


def test_liquipedia_and_entity_photo_lookup(monkeypatch):
    monkeypatch.setattr("src.news_fetcher._LIQUIPEDIA_CACHE", {})
    with patch("src.news_fetcher.requests.get") as mock_get:
        search_resp = MagicMock()
        search_resp.json.return_value = {"query": {"search": [{"title": "Kyedae"}]}}
        parse_resp = MagicMock()
        parse_resp.json.return_value = {
            "parse": {
                "text": {
                    "*": '<div class="infobox-image"><img src="/commons/images/kyedae.jpg"/></div>'
                }
            }
        }
        mock_get.side_effect = [search_resp, parse_resp]
        img = _search_liquipedia_image("Valorant streamer Kyedae")
        assert img == "https://liquipedia.net/commons/images/kyedae.jpg"

    monkeypatch.setattr("src.news_fetcher._RESOLVED_GNEWS_CACHE", {})
    with patch("src.news_fetcher.requests.get") as mock_get, patch("src.news_fetcher.requests.post") as mock_post:
        g_resp = MagicMock(
            text='<c-wiz data-p="%.@.1,2,3,4,5,6,&quot;a&quot;,&quot;b&quot;]"></c-wiz>'
        )
        b_resp = MagicMock(text=')]}\'\n\n[["wrb.fr","Fbv4je","[\\"garturlres\\",\\"https://publisher.example/story\\"]"]]')
        mock_get.return_value = g_resp
        mock_post.return_value = b_resp
        assert (
            resolve_article_url("https://news.google.com/rss/articles/CBMiTest")
            == "https://publisher.example/story"
        )

    with patch("src.agent._search_valorant_image", return_value=None), patch(
        "src.agent.search_feature_image", return_value="https://liquipedia.net/commons/images/tenz.jpg"
    ) as mock_search:
        used: set[str] = set()
        found = _find_entity_image_from_text("TenZ announces major update", used)
        assert found == "https://liquipedia.net/commons/images/tenz.jpg"
        mock_search.assert_called_with("TenZ", exclude_urls=used, allow_steam=False)


def test_reel_maker_renders_1080x1920_beat_frame():
    article = NewsArticle(
        title="Valorant Players Slam New Ranked Rollback",
        url="https://example.com/val-drama",
        source="Dexerto Valorant",
        published_at=datetime.now(timezone.utc),
        summary="Players report ranked issues.",
    )
    beat = ReelBeat(
        on_screen_title="RIOT SPARKS BACKLASH",
        narration="Valorant players are furious after ranked matchmaking broke overnight.",
        highlight_tag="CONTROVERSY",
    )
    pkg = PostPackage(
        article=article,
        post_format="reel",
        category_tag="VALORANT DRAMA",
        headline="Valorant Ranked Backlash",
        subheadline="Community reacts to rollback",
        reel_beats=[beat],
    )
    maker = ReelMaker(BrandConfig(), ReelConfig())
    transparent_portrait = Image.new("RGBA", (600, 800), (255, 59, 92, 0))
    frame = maker._render_beat_frame(pkg, beat, 0, 4, transparent_portrait, None)
    assert frame.size == (REEL_W, REEL_H)
    assert frame.mode == "RGB"

    # Verify dark monochrome transparent logo + portrait face crop both render cleanly
    dark_logo = Image.new("RGBA", (500, 300), (0, 0, 0, 0))
    for x in range(100, 400):
        for y in range(80, 220):
            dark_logo.putpixel((x, y), (10, 10, 10, 255))
    logo_frame = maker._render_beat_frame(pkg, beat, 1, 4, dark_logo, None)
    assert logo_frame.size == (REEL_W, REEL_H)

    tall_card = Image.new("RGB", (268, 640), (140, 80, 220))
    card_frame = maker._render_beat_frame(pkg, beat, 2, 4, tall_card, None)
    assert card_frame.size == (REEL_W, REEL_H)


def test_build_synced_ass_subtitles_creates_chunked_events():
    beat = ReelBeat(
        on_screen_title="TEST HOOK",
        narration="Riot just sparked huge backlash across the Valorant ranked community today.",
        highlight_tag="CONTROVERSY",
    )
    ass = build_synced_ass_subtitles([(beat, 0.0, 4.0)])
    assert "PlayResX: 1080" in ass
    assert "PlayResY: 1920" in ass
    assert "Dialogue:" in ass
    assert "RIOT JUST" in ass
    assert "135,155" in ass


def test_broll_extractor_detects_caption_bar():
    from PIL import ImageDraw

    clean_img = Image.new("RGB", (480, 270), color=(70, 95, 85))
    assert not frame_has_caption_bar(clean_img)

    captioned = Image.new("RGB", (480, 270), color=(70, 95, 85))
    draw = ImageDraw.Draw(captioned)
    draw.rectangle((100, 150, 380, 180), fill=(5, 5, 5))
    draw.text((130, 160), "LOL KILLED HIM", fill=(255, 255, 255))
    assert frame_has_caption_bar(captioned)


def test_pick_beat_split_points_snaps_to_silence():
    windows = pick_beat_split_points(
        ["First short hook.", "Second beat explaining details.", "Third beat final question?"],
        total_duration=12.0,
        silence_midpoints=[2.95, 7.6],
    )
    assert len(windows) == 3
    assert windows[0] == (0.0, 2.95)
    assert windows[1] == (2.95, 7.6)
    assert windows[2] == (7.6, 12.0)


def test_select_broll_clips_rotates_unused_first(tmp_path: Path):
    for i in range(1, 9):
        (tmp_path / f"broll_{i:02d}.mp4").write_bytes(b"mp4")

    state = StateManager.load(tmp_path / "state.json")
    pick1 = select_broll_clips(tmp_path, count=4, recent_used=state.recent_broll_clips)
    assert len({p.name for p in pick1}) == 4

    state.record_broll_usage([p.name for p in pick1])
    state.save()
    reloaded = StateManager.load(tmp_path / "state.json")

    pick2 = select_broll_clips(tmp_path, count=4, recent_used=reloaded.recent_broll_clips)
    assert len({p.name for p in pick2}) == 4
    assert {p.name for p in pick1}.isdisjoint({p.name for p in pick2})


def test_detect_vertical_gameplay_bounds_ignores_caption_bars():
    from PIL import ImageDraw

    img = Image.new("RGB", (540, 960), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Top black caption bar text
    draw.text((80, 90), "Can I clutch?", fill=(255, 255, 255))
    # Active bright/midtone gameplay box in center
    draw.rectangle((0, 220, 540, 740), fill=(65, 110, 95))
    bounds = detect_vertical_gameplay_bounds(img)
    assert bounds is not None
    y_top, y_bot = bounds
    assert 220 <= y_top <= 240
    assert 720 <= y_bot <= 740


def test_youtube_metadata_and_data_api_v3_upload(tmp_path: Path):
    article = NewsArticle(
        title="Valorant Patch Notes Break Ranked",
        url="https://example.com/val-patch",
        source="Dexerto Valorant",
        published_at=datetime.now(timezone.utc),
        summary="Big patch.",
    )
    pkg = PostPackage(
        article=article,
        post_format="reel",
        category_tag="PATCH NOTES",
        headline="Riot Just Nerfed Clove Again In Valorant",
        subheadline="Players react to new patch.",
        caption="Riot changed Clove smoke cooldowns.",
        hashtags=["#Valorant", "#RiotGames", "#Clove"],
    )
    meta = build_youtube_metadata(pkg, related_longform_url="https://www.youtube.com/watch?v=weekly1")
    assert meta["title"].endswith("#Shorts")
    assert len(meta["title"]) <= 60
    assert "Watch the full weekly Valorant breakdown: https://www.youtube.com/watch?v=weekly1" in meta["description"]
    assert "#valorant #shorts #valorantupdates" in meta["description"]
    assert "valorant" in meta["tags"]
    assert "valorantupdates" in meta["tags"]

    mp4 = tmp_path / "reel.mp4"
    mp4.write_bytes(b"fake_mp4_bytes")

    # 1. Env-var credentials (GitHub Actions mode)
    yt_env = YouTubePublisher(
        YouTubeConfig(privacy_status="public", credentials_dir=str(tmp_path / "creds")),
        client_id="cid",
        client_secret="csec",
        refresh_token="rtok",
    )
    assert yt_env.is_configured()

    fake_creds = MagicMock(valid=True, expired=False)
    fake_insert_req = MagicMock()
    fake_insert_req.next_chunk.side_effect = [
        (MagicMock(progress=lambda: 0.5), None),
        (None, {"id": "yt_vid_999", "status": {"privacyStatus": "public"}}),
    ]
    fake_youtube = MagicMock()
    fake_youtube.videos.return_value.insert.return_value = fake_insert_req

    with patch("src.youtube.Credentials", return_value=fake_creds), patch(
        "src.youtube.build", return_value=fake_youtube
    ) as mock_build, patch("src.youtube.MediaFileUpload") as mock_media:
        result = yt_env.publish(mp4, pkg)

    assert result.video_id == "yt_vid_999"
    assert result.url == "https://www.youtube.com/shorts/yt_vid_999"
    assert result.studio_url == "https://studio.youtube.com/video/yt_vid_999/edit"
    assert result.privacy_status == "public"
    mock_build.assert_called_once_with("youtube", "v3", credentials=fake_creds)
    mock_media.assert_called_once_with(
        str(mp4), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True
    )
    insert_kwargs = fake_youtube.videos.return_value.insert.call_args.kwargs
    assert insert_kwargs["part"] == "snippet,status"
    assert insert_kwargs["body"]["snippet"]["categoryId"] == "20"
    assert insert_kwargs["body"]["status"]["privacyStatus"] == "public"

    # 2. Local credentials/youtube_token.json mode (9-Minute Breakdown style)
    creds_dir = tmp_path / "local_creds"
    creds_dir.mkdir()
    token_file = creds_dir / "youtube_token.json"
    token_file.write_text('{"refresh_token": "r1"}', encoding="utf-8")

    yt_local = YouTubePublisher(
        YouTubeConfig(privacy_status="private", credentials_dir=str(creds_dir)),
        client_id="",
        client_secret="",
        refresh_token="",
    )
    assert yt_local.is_configured()

    file_creds = MagicMock(valid=True, expired=True, refresh_token="r1")
    file_creds.to_json.return_value = '{"refresh_token": "r1", "token": "refreshed"}'
    with patch("src.youtube.Credentials.from_authorized_user_file", return_value=file_creds), patch(
        "src.youtube.Request"
    ), patch("src.youtube.build", return_value=fake_youtube), patch("src.youtube.MediaFileUpload"):
        fake_insert_req.next_chunk.side_effect = [
            (None, {"id": "yt_local_456", "status": {"privacyStatus": "private"}})
        ]
        res_local = yt_local.publish(mp4, pkg)

    file_creds.refresh.assert_called_once()
    assert "refreshed" in token_file.read_text(encoding="utf-8")
    assert res_local.video_id == "yt_local_456"
    assert res_local.privacy_status == "private"


def test_youtube_and_instagram_comment_replies():
    # YouTube: skips threads we authored or already replied to
    yt_pub = YouTubePublisher(
        YouTubeConfig(),
        client_id="cid",
        client_secret="csec",
        refresh_token="rtok",
    )
    fake_creds = MagicMock(valid=True, expired=False)
    fake_yt = MagicMock()
    fake_yt.channels.return_value.list.return_value.execute.return_value = {
        "items": [{"id": "UC_ME", "contentDetails": {"relatedPlaylists": {"uploads": "UU_ME"}}}]
    }
    fake_yt.playlistItems.return_value.list.return_value.execute.return_value = {
        "items": [{"contentDetails": {"videoId": "vid1"}, "snippet": {"title": "Patch Notes", "description": "Clove"}}]
    }
    fake_yt.commentThreads.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "id": "th_unanswered",
                "snippet": {
                    "totalReplyCount": 0,
                    "topLevelComment": {
                        "id": "yt_c1",
                        "snippet": {
                            "authorChannelId": {"value": "UC_VIEWER"},
                            "authorDisplayName": "ViewerOne",
                            "textDisplay": "Nerf Clove already!",
                        },
                    },
                },
            },
            {
                "id": "th_already_replied",
                "snippet": {
                    "totalReplyCount": 1,
                    "topLevelComment": {
                        "id": "yt_c2",
                        "snippet": {
                            "authorChannelId": {"value": "UC_VIEWER2"},
                            "authorDisplayName": "ViewerTwo",
                            "textDisplay": "Nice vid",
                        },
                    },
                },
                "replies": {
                    "comments": [{"snippet": {"authorChannelId": {"value": "UC_ME"}, "textDisplay": "Thanks!"}}]
                },
            },
        ]
    }
    fake_yt.comments.return_value.insert.return_value.execute.return_value = {"id": "yt_rep_1"}

    with patch("src.youtube.Credentials", return_value=fake_creds), patch("src.youtube.build", return_value=fake_yt):
        pending_yt = yt_pub.list_unanswered_comments()
        assert len(pending_yt) == 1
        assert pending_yt[0]["comment_id"] == "yt_c1"
        rep_id = yt_pub.reply_to_comment("yt_c1", "Haha Clove mains won't like that!")
        assert rep_id == "yt_rep_1"
        assert fake_yt.comments.return_value.insert.call_args.kwargs["body"]["snippet"]["parentId"] == "yt_c1"

    # Instagram: skips comments already replied to by @cardinalchaos.gg
    ig_pub = InstagramPublisher(InstagramConfig(), ig_user_id="178414000", access_token="EAAtest")
    with patch.object(ig_pub, "_get") as mock_get, patch.object(ig_pub, "_post") as mock_post:
        mock_get.side_effect = [
            {"id": "178414000", "username": "cardinalchaos.gg"},
            {
                "data": [
                    {
                        "id": "ig_m1",
                        "permalink": "https://www.instagram.com/reel/abc/",
                        "caption": "Riot banned 2.5M accounts",
                        "comments_count": 2,
                    }
                ]
            },
            {
                "data": [
                    {
                        "id": "ig_c1",
                        "text": "Need to ban 2.5M more",
                        "from": {"id": "999", "username": "fan1"},
                        "replies": {"data": []},
                    },
                    {
                        "id": "ig_c2",
                        "text": "Already answered",
                        "from": {"id": "888", "username": "fan2"},
                        "replies": {"data": [{"id": "ig_r0", "text": "Facts", "from": {"id": "178414000", "username": "cardinalchaos.gg"}}]},
                    },
                ]
            },
        ]
        mock_post.return_value = {"id": "ig_rep_1"}
        pending_ig = ig_pub.list_unanswered_comments()
        assert len(pending_ig) == 1
        assert pending_ig[0]["comment_id"] == "ig_c1"
        assert ig_pub.reply_to_comment("ig_c1", "True, ranked would feel way cleaner.") == "ig_rep_1"
        assert mock_post.call_args.args == ("ig_c1/replies", {"message": "True, ranked would feel way cleaner."})


def test_growth_upgrades_series_layouts_hook_scorer_analytics_and_thumbnail(tmp_path: Path):
    # 1. Series & layout rotation
    assert choose_next_series_format(["news_drama"], has_qa_question=False) == "myth_vs_fact"
    assert choose_next_series_format(["news_drama", "myth_vs_fact"], has_qa_question=True) == "comment_qa"
    assert choose_next_layout_mode(["split_screen"]) == "gameplay_overlay"
    assert choose_next_layout_mode(["gameplay_overlay"]) == "split_screen"

    # 2. Gameplay overlay frame rendering & weekly 1280x720 thumbnail
    article = NewsArticle(
        title="Valorant Patch Notes Break Ranked",
        url="https://example.com/val",
        source="Dexerto",
        published_at=datetime.now(timezone.utc),
        summary="Summary.",
    )
    beat = ReelBeat(on_screen_title="CLOVE NERFED AGAIN?", narration="Clove got nerfed hard.", highlight_tag="MYTH VS FACT")
    pkg = PostPackage(
        article=article,
        post_format="reel",
        category_tag="MYTH VS FACT",
        headline="Clove Nerf Breakdown",
        subheadline="Real numbers inside.",
        reel_beats=[beat],
    )
    maker = ReelMaker(BrandConfig(), ReelConfig())
    overlay_frame = maker._render_beat_frame(pkg, beat, 0, 5, Image.new("RGB", (600, 400), (40, 90, 200)), None, layout_mode="gameplay_overlay")
    assert overlay_frame.size == (REEL_W, REEL_H)
    assert overlay_frame.mode == "RGB"

    thumb_out = tmp_path / "thumb.jpg"
    render_weekly_thumbnail(BrandConfig(), "VALORANT IS IN TROUBLE", None, thumb_out)
    with Image.open(thumb_out) as im:
        assert im.size == (THUMB_W, THUMB_H)
        assert im.format == "JPEG"

    # 3. Hook scorer & fact-checker rewrite
    agent = object.__new__(GamingNewsAgent)
    agent.brand_config = BrandConfig()
    agent._call_json = MagicMock(
        return_value={
            "hook_score": 9,
            "yt_title": "Valorant Clove Nerf Explained",
            "debate_question": "Did Clove actually deserve another smoke nerf?",
            "beats": [{"idx": 0, "on_screen_title": "RIOT NERFED CLOVE AGAIN", "narration": "So Riot just hit Clove with another huge smoke nerf."}],
        }
    )
    reviewed = agent._review_and_sharpen_reel_package(pkg, "Riot nerfed Clove smoke duration.", min_hook_score=8)
    assert reviewed.hook_score == 9
    assert reviewed.yt_title == "Valorant Clove Nerf Explained"
    assert "Clove" in reviewed.debate_question
    assert reviewed.reel_beats[0].on_screen_title == "RIOT NERFED CLOVE AGAIN"

    # 4. Analytics sync updates state & ranks top_performing_posts
    state_file = tmp_path / "state.json"
    state = StateManager.load(state_file)
    state.record_post("https://ex.com/1", "Post 1", "Src", "reel", instagram_media_id="ig_1", youtube_video_id="yt_1", headline="Hook One")
    state.record_post("https://ex.com/2", "Post 2", "Src", "reel", instagram_media_id="ig_2", youtube_video_id="yt_2", headline="Hook Two")
    state.save()

    fake_yt = MagicMock()
    fake_yt.is_configured.return_value = True
    fake_yt.fetch_video_metrics.return_value = {
        "yt_1": {"views": 1200, "likes": 45, "comments": 4},
        "yt_2": {"views": 8500, "likes": 320, "comments": 28},
    }
    fake_ig = MagicMock()
    fake_ig.fetch_media_metrics.return_value = {
        "ig_1": {"views": 900, "likes": 30, "comments": 1, "shares": 2, "saves": 3},
        "ig_2": {"views": 4100, "likes": 210, "comments": 14, "shares": 19, "saves": 25},
    }
    with patch("src.analytics.YouTubePublisher", return_value=fake_yt), patch("src.analytics.InstagramPublisher", return_value=fake_ig):
        summary = sync_analytics(config_path=Path("config/settings.yaml"), state_path=state_file)

    assert summary["updated_records"] == 2
    assert summary["top_performers"][0]["title"] == "Hook Two"
    reloaded = StateManager.load(state_file)
    assert reloaded.posted_articles[1].yt_views == 8500
    assert reloaded.posted_articles[1].ig_shares == 19

    # 5. Wide team logos (e.g. 600x91) must not be dropped by _download_visual
    from io import BytesIO
    from src.reel_maker import _download_visual

    buf = BytesIO()
    Image.new("RGBA", (600, 91), (220, 20, 40, 255)).save(buf, format="PNG")
    with patch("src.reel_maker.requests.get") as mock_get:
        mock_get.return_value = MagicMock(content=buf.getvalue(), raise_for_status=MagicMock())
        wide_img = _download_visual("https://liquipedia.net/commons/images/wide_logo.png")
    assert wide_img is not None
    assert wide_img.size == (600, 91)

    # 6. Later beats with failed image downloads reuse earlier working beat visuals (never blank cards)
    rendered_visuals: list[Image.Image | None] = []
    orig_overlay = maker._render_overlay_hud

    def capture_overlay(*args, **kwargs):
        rendered_visuals.append(kwargs["beat_visual"] if "beat_visual" in kwargs else args[4])
        return orig_overlay(*args, **kwargs)

    fallback_pkg = PostPackage(
        article=article,
        post_format="reel",
        category_tag="VCT DRAMA",
        headline="Player Joins New Roster",
        subheadline="Roster move breakdown.",
        reel_beats=[
            ReelBeat(on_screen_title="BEAT ONE", narration="First line.", image_url="https://ok.example/1.png"),
            ReelBeat(on_screen_title="BEAT TWO", narration="Second line.", image_url="https://broken.example/404.png"),
        ],
    )
    ok_img = Image.new("RGB", (600, 400), (50, 120, 220))
    dummy_wav = tmp_path / "dummy.wav"
    dummy_wav.write_bytes(b"RIFF")

    def fake_dl(url, referer_url=None):
        return ok_img if url == "https://ok.example/1.png" else None

    with patch("src.reel_maker._download_visual", side_effect=fake_dl), patch(
        "src.reel_maker.select_broll_clips", return_value=[]
    ), patch(
        "src.reel_maker._synthesize_all_beats_tts",
        return_value=[(dummy_wav, 1.5), (dummy_wav, 1.5)],
    ), patch(
        "src.reel_maker.subprocess.run"
    ), patch.object(
        maker, "_render_overlay_hud", side_effect=capture_overlay
    ):
        maker.render_reel(fallback_pkg, tmp_path / "fallback_render", layout_mode="gameplay_overlay")

    assert len(rendered_visuals) == 3
    assert all(v is ok_img for v in rendered_visuals)
