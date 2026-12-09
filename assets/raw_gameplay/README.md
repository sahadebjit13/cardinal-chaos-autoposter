# Raw Valorant Gameplay Drop Folder

Drop any raw Valorant gameplay recordings (`.mp4`, `.mov`, `.mkv`, `.webm`) into this folder.
Files here are **gitignored** so large recordings are never pushed to GitHub.

Then run one command to automatically:
1. Skip any frames containing CapCut caption banners
2. Crop out top/bottom letterbox bars (if vertical) or center-crop `1080×960` (if widescreen)
3. Save compact 7-second B-roll clips into `assets/broll/`
4. Commit & push them to GitHub for your 24/7 cloud Reels workflow

```powershell
.\.venv\Scripts\python.exe -m src.broll_extractor --push
```

Or extract directly from an external file/folder (e.g. `C:\Users\AMD\Videos\CapCut\my_game.mp4`):

```powershell
.\.venv\Scripts\python.exe -m src.broll_extractor "C:\Users\AMD\Videos\CapCut\my_game.mp4" --max-clips 6 --push
```
