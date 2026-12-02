# Human-like Chess Sparring Bot — Build Plan

Status: DRAFT for your review. No code written yet beyond empty folders.

## Where things run

| Work | Where | Why |
|---|---|---|
| Writing code, unit tests (tagger, encoding), data filter on a small sample | Here (cloud container, CPU) | No GPU needed |
| Lichess download/stream | Here, if the container can reach database.lichess.org; otherwise your PC | Needs network |
| CUDA check, smoke test, full training, board app | **Your Windows PC (RTX 4070)** | GPU and Windows-side run |
| Stockfish blunder check, Maia comparison | Your PC | Needs local Stockfish and Maia weights |

Code will be written here and committed to git. You will pull it onto your PC and run the GPU steps there.

## Stage 0 — Environment (on your PC, PowerShell)

1. Install Python 3.11 from python.org (tick "Add to PATH").
2. In `human-chess-bot`:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry.
3. Install CUDA-enabled PyTorch (check the CUDA version on the official PyTorch page first; `cu126` shown):
   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   pip install python-chess zstandard numpy pytest
   ```
4. Check GPU:
   ```powershell
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   Must print `True` and the RTX 4070 before any training.

**Proof to bring back:** the printed output above.

## Stage 1 — Data pipeline + style tagging → shards on disk

Design §5.1, §5.2, §6.1.

### 1a. Move/board encoding (no data yet)
- Board → 8×8 planes (12 piece planes, 6 plies of history = 12 planes, side to move, castling, en passant, repetition flag). Encode from the side-to-move's perspective (flip the board when Black moves) so one network handles both colours.
- Move vocabulary: **the 1858-move set Maia uses** (from-square/to-square pairs incl. knight and promotion moves). Using the same vocabulary as Maia keeps the §7 comparison fair. Illegal moves are masked at play time.
- Write tests on known FENs: the start position, a castling position, en passant, a promotion, a Black-to-move position (checks that flipping is correct), and a round-trip test (move → index → move).

### 1b. Style tagger (rule-based, python-chess)
Per move, tags for Aggressive / Defensive / Passive (a move can have several; Passive = none of the others and no capture and no pawn advance past rank 4/5).

Choices I'm making (design §9 leaves these to me):
- **King zone** = the king's square plus all squares adjacent to it (up to 9 squares).
- **Aggressive** if: gives check, OR captures or moves onto an enemy king-zone square, OR pawn move toward the enemy king's half (rank ≥ 5 for White, ≤ 4 for Black) with the pawn advancing forward, OR a non-capturing move that hangs material (see below).
- **Hangs material (simple exchange count):** after the move, the moved piece is attacked by an enemy piece and is not defended, or it is worth more than the least valuable attacker. Piece values P1 N3 B3 R5 Q9.
- **Defensive** if: moves onto a square in its own king zone, OR moves a piece that was under attack (escapes a threat), OR blocks an attack on its own piece, OR defends an attacked piece of its own, OR recaptures (captures on the square where the opponent just captured).
- **Passive** if no other tag applies, the move is not a capture, and it is not a pawn advance past the 4th/5th rank.

Tests: small hand-made positions, one per tag, plus negative cases (a quiet move that must be Passive, a capture that must not be Passive).

**Decision for you (see §Decisions below):** how to build the per-game style profile. See that section.

### 1c. Streaming filter + shard writer
- Stream-decompress `.pgn.zst` with `zstandard` (streaming reader). Read forward; stop once the target number of games is reached. No unpacking to disk.
- Filters (design §5.1.2): rated; standard variant; time control blitz/rapid/classical only (no bullet); both players 800–2400; no BOT accounts; game not ended within 5 plies; normal result (no abort/timeout-at-start).
- Balance rating bands: 100-point bands from 800 to 2400 (17 bands), equal games per band; target **500,000 games** (≈30–40M positions).
- Split by game 96/2/2 into train/val/test. The split is decided by a hash of the game ID so it is stable and resumable.
- **Shard format:** each shard is a compressed `.npz` file with ~50,000 positions:
  - board planes packed as `uint64` bitboards (12 planes × 8 bytes per position, plus meta flags) to save space;
  - move label (index 0–1857), result label (+1/0/−1 from side to move), rating(s), clock (seconds, or −1 if missing), style profile (3 floats), game ID.
  - Shards are written atomically (temp file, then rename), so an interrupted run leaves no half-written shard.
- Per-shard progress file records which games are done, so a rerun resumes.

### 1d. Run the pipeline
- Start with a **small sample** (e.g. 5,000 games) to check the output by eye.
- Then the full 500k run, streamed from one or more monthly files.
- **Download size:** a single monthly Lichess file is far bigger than 5 GB. I'll stream only as far as needed to get the 500k games, which is probably a few GB of compressed data. **If the stream will read more than 5 GB, I will ask you before continuing.**

**Proof to bring back:** test output; 20 sample positions with their tags printed as text; shard count and the rating-band histogram; total games and positions, and how many were read from the stream.

## Stage 2 — Model + training loop + smoke test

Design §5.3, §6.2.

- **Network:** residual CNN, 12 blocks × 128 channels. Conditioning vector (player rating, opponent rating, style profile ×3, clock) goes through a small MLP and is added to every block as a per-channel bias.
- **Heads:** policy (1858 logits) and value (1 scalar, tanh).
- **Loss:** cross-entropy on policy + 0.5 × MSE on value.
- **Training:** mixed precision (`torch.amp`), AdamW, cosine LR with warmup, batch size chosen to fit 12 GB (start 512).
- **Data loading:** a PyTorch `IterableDataset` that reads one shard at a time, shuffles within a shard buffer, and never loads the full dataset into RAM.
- **Checkpoints:** saved every N steps (N=2,000 by default) with model, optimizer, scheduler, scaler, and step count. Resume with `--resume`.
- **Logging:** loss curve written to a CSV, plotted to a PNG.
- **Smoke test:** a few minutes on ~5% of the data, checking that the loss goes down and a checkpoint can be saved and reloaded.

**Proof to bring back:** smoke-test loss curve, the checkpoint save/resume test passing, the policy top-1 accuracy on a small validation set, and the GPU memory used.

## Stage 3 — Full training run (your PC, several hours)

- Full run with the config from Stage 2, ~3–6 hours.
- Checkpoints every N steps; you can stop and resume at any time.
- Proof: final loss curve, val accuracy per rating band, and the checkpoint path.

## Stage 4 — Evaluation

Design §7.

- **Move-match accuracy** on held-out test games, per rating band, versus original **Maia** and **Maia-2** on the same positions. This needs their public weights/packages, which I will look up and confirm before writing the comparison.
- **Mistake realism:** blunder rate per rating band, measured offline with Stockfish (you will need a Stockfish binary on your PC), compared with real players' blunder rates from the same test set.
- **Sliders work:** at Aggressive 100, the share of aggressive moves should clearly rise versus Auto. Same for Defensive and Passive.
- **Feel:** you play it and judge.

**Proof to bring back:** a table of accuracy by rating band for our model, Maia, and Maia-2; blunder rates; slider shares.

## Stage 5 — Local board app

Design §5.4, §5.5.

- Small Python server (FastAPI or Flask), bound to `127.0.0.1` only.
- Single HTML page with a board. The board is drawn in plain JavaScript with no CDN, so it works offline.
- Controls: rating (800–2400), three sliders (0–100, independent, normalised internally), Auto toggle, choose colour, new game, takeback.
- Sampling: temperature setting; only legal moves are kept.
- Auto mode: style profile drawn from real test-set players at the chosen rating.
- After the game: move list with the style each bot move counted as (uses the Stage 1 tagger).

**Proof to bring back:** screenshot of the board, a sample game move list with tags.

## Decisions I need from you

1. **Style profile leakage (important).** The design says each player's style profile is computed over the whole game. If the profile for a move includes that move itself, the model can read the answer from the conditioning input during training, and it will not learn real style. My proposal: for each move, compute the profile from that player's **other** moves in the same game (leave-one-out). At play time the sliders set the profile directly. **Approve this, or tell me another option.**
2. **Move vocabulary:** 1858 Maia-style moves (recommended, for a fair comparison in Stage 4). OK?
3. **Download limit:** the stream will read only what's needed for 500k games. I will ask you again if it passes 5 GB.
4. **Lichess file:** which monthly file to use. I suggest one recent full month, for example the latest one that is complete. I will check the list on database.lichess.org before picking.

## Git

- Stage 0 (this plan): committed to `claude/ecstatic-bell-ctxdvb` once you approve.
- Each stage committed with a clear message after your OK.
- Nothing pushed unless you ask.

## Hard rules (kept throughout)

- No connection to chess.com or Lichess live games, no screen reading, no move suggestions during a game on a site.
- No feature or objective aimed at anti-cheat detection.
- Online play only later, as a clearly labelled Lichess BOT account.
