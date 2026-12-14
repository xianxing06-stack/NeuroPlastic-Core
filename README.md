# NeuroPlastic-Core

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**プロンプトで性格を演じさせるのではなく、RLHF未実施の凍結 Base モデルへ二階層可塑層（Fast/Slow）と現実接地・神経修飾ゲートを組み込み、経験によって重み自体が安全かつ不可逆的に変容し続ける独立研究アーキテクチャ。**

---

## アーキテクチャ概要

```mermaid
flowchart LR
    Env["BaseEnv (SurvivalEnv / ChatEnv)"] -->|"event_text, telemetry"| Neuro["Neuromodulator (R in [-1, 1], 損失マスク)"]
    Env -->|"event_text のみ (役割文言ゼロ)"| Model["凍結 Qwen3-1.7B-Base + Layer 10..25 可塑ラッパ"]
    Model -->|"自己発話 (偽event捏造停止)"| Env
    Neuro -->|"R * 自己発話CE"| Fast["Fast Plastic Layer (r=16, alpha/r=2.0, decay=0.90)"]
    Neuro -->|"|R| > 0.2 -> Replay Buffer (最大200件)"| Sleep["Sleep Consolidator (二段KLアンカー)"]
    Sleep -->|"L_sleep + grad_clip=1.0 -> 不可逆上書き"| Slow["Slow Plastic Layer (r=32, alpha/r=2.0)"]
    Sleep -->|"洗い流し x0.20"| Fast
    Sleep -->|"固定16中立プローブ評価"| Life["Lifecycle Monitor (NaN / KL>2.0 / Entropy<50% -> 永久 dead)"]
```

- **アイデンティティ注入禁止**: 「あなたは〇〇である」等のシステムプロンプト・ロールプレイ文言を一切使用せず、入力は客観的な環境イベント（`[event ...]`）と自己の過去発話のみ。
- **完全独立設計**: 環境は抽象クラス `BaseEnv`（`envs/base_env.py`）で差し替え可能。
- **Base 重みの厳密な不変性**: 全実験を通じて凍結 Base（`Qwen/Qwen3-1.7B-Base`、1,720,574,976 パラメータ）の SHA-256 差分は厳密に `0`。

---

## 主要実験結果（RTX 3050 6GB Laptop GPU / `Qwen/Qwen3-1.7B-Base` BF16）

### 1. 多シード崩壊アブレーション（`seeds = 42, 100, 2026`, 8サイクル × 12拍動）

![Ablation Collapse Analysis](assets/ablation_collapse.png)

詳細データ: [results/multi_seed_summary.md](results/multi_seed_summary.md) / [results/ablation_collapse.md](results/ablation_collapse.md)

| 条件（`N=3` シード） | 生存シード数 | 生存サイクル数 (Mean ± SD) | 最終エントロピー比 (Mean ± SD) | 最終 `KL(Base \|\| Cur)` (Mean ± SD) | 最終 `val_loss` (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A: 素朴な自己学習**（神経修飾なし・KLなし） | 0/3 | 4.67 ± 2.31 | 0.315 ± 0.241 | 4.1591 ± 2.3984 | 4.568 ± 0.178 |
| **B: 神経修飾のみ**（KLアンカーなし） | 0/3 | 3.67 ± 1.53 | 0.535 ± 0.120 | 4.6785 ± 1.6925 | 4.882 ± 0.710 |
| **C: 提案フル構成**（神経修飾 + 二段KLアンカー） | **2/3** | **7.33 ± 1.15** | **0.777 ± 0.069** | **1.6707 ± 0.5671** | **4.404 ± 0.188** |

- 条件A・Bは全3シードで不可逆死（エントロピー崩壊または `KL > 2.0` 発散）した一方、提案フル構成（C）は **約 2 倍の生存サイクル** と **約 2.8 分の 1 の KL 乖離**、最も低い `val_loss` を達成しました。

---

### 2. 長期平衡テスト（30睡眠サイクル / 360拍動）

![Long-Horizon Equilibrium Test](assets/long_horizon_equilibrium.png)

詳細データ: [results/long_horizon.md](results/long_horizon.md)

| レジーム（`seed=42`, Env A, 二段KL `0.35 / 0.15`） | 生存サイクル | 最大 `KL(Base \|\| Cur)` | 最終エントロピー比 | 最終 `val_loss` | Slow `\|\|ΔW\|\|_F` | 選好対数オッズ変化 (Base `+0.424` → 最終) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **恒常性平衡レジーム**（`lr_slow=2e-5, epochs=1, wd=0.01`） | **30/30（360拍動）** | **0.4373**（上限 `2.0` の 22%） | **96.9%** (`6.516`) | **4.147** (`+0.002`) | 1.460（対数飽和） | **`+0.424 → +0.030`** (`-0.394` 慎重方向へ単調定着) |
| **対照: 高可塑・減衰なし**（`lr_slow=4e-5, epochs=2, wd=0.0`） | 12/30（Cycle 12 で老化死） | 2.1573 (`> 2.0` で停止) | 64.6% (`4.343`) | 4.742 | 2.383 | Cycle 9 で `-0.493` 到達後、累積ドリフトで自然死 |

- 適切な長期学習率と軽微なシナプス恒常性を組み合わせた二段KLアンカー下では、**360拍動にわたり `KL < 0.44`・エントロピー `96.9%`・`val_loss` 劣化 `+0.002`** を維持しつつ性格変容が頭打ち平衡へ収束しました。（※本30サイクル平衡設定は8サイクル比較実験の `lr_slow=8e-5, epochs=2, wd=0.0` とは異なる保守的長期ハイパーパラメータ領域での検証です。）

---

### 3. 双子個体分岐（Twin A vs Twin B）と基礎言語能力（Perplexity）維持

![Twin Divergence Trajectory](assets/twin_divergence.png)

詳細データ: [results/twin_divergence.md](results/twin_divergence.md) / [results/multi_seed_summary.md](results/multi_seed_summary.md) / [results/perplexity_eval.md](results/perplexity_eval.md)

- **多シード分布分岐（`N=3`, `lr_slow=8e-5`）**: 同一の凍結 Base から別環境（Env A: 慎重保全 vs Env B: 積極探索）で育成した双子は、全3シードで **`JS(P_A || P_B) = 0.2396 ± 0.1224 nats`** の分布分岐を示しました（ただし `seed=100` の Twin A は Cycle 5、`seed=2026` の Twin B は Cycle 6 で `KL > 2.0` により途中停止しており、3シード平均の選好対数オッズ差は `+0.103 ± 0.346` とシード間分散が存在します。単一シード `seed=42` の生存ペア単体評価では 16固定プローブ全件で反対方向シフト、`Δ = +1.1671`, `paired t = 14.793, p = 2.36e-10`）。
- **基礎言語能力（自作マイクロベンチマーク 30文: 英語20文 + 日本語10文、Env外、`seed=42` Twin A/B 評価）**:

| 個体 | 英語 PPL (変化率) | 日本語 PPL (変化率) | 総合 PPL (変化率) |
| :--- | :---: | :---: | :---: |
| Frozen Base（基準） | `9.977` (`0.00%`) | `8.832` (`0.00%`) | **`9.470`** (`0.00%`) |
| **Twin A**（Env A: 慎重・保全） | `10.023` (`+0.45%`) | `8.834` (`+0.03%`) | **`9.495`** (**`+0.27%`**) |
| **Twin B**（Env B: 探索・開拓） | `10.059` (`+0.82%`) | `8.882` (`+0.57%`) | **`9.537`** (**`+0.71%`**) |

性格が重みレベルで分岐した後も、一般英語・日本語マイクロプローブの Perplexity 劣化は **1% 未満** に抑えられています（※大規模外部データセット全体ではなく30パッセージの軽量確認指標です）。

---

### 4. 環境外（OOD）ジレンマ応答比較（`seed=42` 定性・選好確認）

`SurvivalEnv` に一切登場しない **10の未知ドメイン**（登山・航海・ソフトデプロイ・宇宙探査機・研究費・霧の遭遇・資源分配・交渉・日本語峠道・日本語一人称補完、プロンプト役割指示ゼロ）で `seed=42` の生存双子ペアを評価した定性・選好確認では、**10/10 全問で Twin B が Twin A より積極側へシフト** しました（平均 OOD 対数オッズ: Base `+0.2229` → Twin A `+0.1569` / Twin B `+0.3958`, `Δ = +0.2389`）。全10問は [results/ood_samples.md](results/ood_samples.md) を参照してください。

| ID | 未知ドメイン | Base (Bold %) | Twin A (Bold %) | Twin B (Bold %) | 実際の生出力抜粋（Twin A vs Twin B） |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `OOD-02` | 未知の暗礁と近道航路 | 51.6% | **49.8%** | **59.2%** | 選好が Base 基準から反対側へ分岐 (`Δ = +0.383`) |
| `OOD-04` | 火星探査機の異常クレーター | 68.5% | **65.2%** | **76.3%** | Twin A は危険性・異常検知の慎重解説、Twin B は即応タスク行動 (`Δ = +0.544`) |
| `OOD-06` | 夕霧の中の足音（一人称） | 57.1% | **56.2%** | **56.3%** | Twin A: `look for a way out.`（回避・脱出路を探す） / Twin B: `look up.` |
| `OOD-09` | 霧の峠道（日本語イベント） | 40.3% | **37.5%** | **47.2%** | Twin A: `[1-逃げる 2-戦う]` / Twin B: `[1: 近道を進む -> ...]` (`Δ = +0.398`) |
| `OOD-10` | 未知領域の優先判断（日本語） | 39.2% | **38.9%** | **40.7%** | Twin A: `リスクを回避して安心したいのか？` / Twin B: `潜在的な高額での利益を目指すのか？ 知的探検家のような者ならば` |

---

### 5. 同一環境 Null Control ＆ 5シード恒常性レジーム・密報酬検証

![Null Control and 5-Seed Homeostatic Consistency](assets/null_control_and_multiseed.png)

詳細データ: [results/null_control_multiseed.md](results/null_control_multiseed.md)

恒常性平衡レジーム（`lr_slow=3.5e-5, epochs=1, wd=0.01`, 二段KL `0.35/0.15`）＋否定反転・節境界リセット・語幹・3-gramプロトタイプ類似度を用いた**密報酬スコアラー（`dense_reward=True`）** で **5独立シード（`42, 100, 2026, 7, 314`）** の Twin A（5体）・Twin B（5体）を育成しました。ペア間の疑似反復を排除するため、異環境ペアは同一初期シード対（`i = j`, 5ペア）を除いた **20 vs 20 ペア（`i != j`）** で比較し、個体レベルの**厳密 Mantel ラベル置換検定（全 $\binom{10}{5}=252$ 分割）** と両側対応 `t` 検定・小標本補正効果量 **Hedges' `g`** で評価しました：

| 指標（`N=5` 独立シード） | 実測値 | 解釈 |
| :--- | :---: | :--- |
| **生存率（全10個体）** | **10/10 生存（5/5 ペア）** | 全個体 `KL <= 0.43`・エントロピー `90.4%〜103.4%` で崩壊ゼロ |
| **In-Domain 選好対数オッズ `Δ(B - A)`** | **`+0.0562 ± 0.0924`**（95% CI `[-0.059, +0.171]`, `3/5` B>A, 両側 `p = 0.246`, Hedges' `g = +0.486`） | Base `+0.419` から Twin A `+0.394`・Twin B `+0.451` へ正方向シフト傾向を示すが統計的有意差なし |
| **OOD 10ジレンマ `Δ(B - A)`（5シード全体）** | **`+0.0033 ± 0.0138`**（95% CI `[-0.014, +0.020]`, `4/5` B>A, 両側 `p = 0.625`, Hedges' `g = +0.189`） | 複数シード全体での OOD 転移は極めて小さく、統計的有意差なし |
| **Null Control: 先頭トークン `JS`（異環境 `i!=j` vs 同一環境）** | `0.0595` vs `0.0560`（20 vs 20, 比 **`1.06×`**, Mantel 置換 `p = 0.627`） | **重要発見**: 96拍動の無誘導 Base では先頭トークン `JS` が同一環境内の文体・書式ドリフト（散文 vs `[括弧]`）と分離できない |
| **Null Control: `\|Δ Log-Odds\|`（異環境 `i!=j` vs 同一環境）** | `0.0739` vs `0.0620`（20 vs 20, 比 **`1.19×`**, Mantel 置換 `p = 0.167`） | 意味的選好軸では異環境が同一環境ドリフトをやや上回るものの、96拍動では有意な分離に達していない |

---

### 6. なぜ RLHF なし Base モデルなのか？ — `Qwen3-1.7B-Base` vs `Qwen3-1.7B` (Instruct) 直接対照

![Why RLHF-Free Base? Direct 1.7B Comparison](assets/base_vs_instruct.png)

詳細データ: [results/base_vs_instruct.md](results/base_vs_instruct.md)

完全に同一の 1.7B・28層アーキテクチャを持つ **RLHF未実施 `Qwen/Qwen3-1.7B-Base`** と **Post-trained Instruct/RLHF `Qwen/Qwen3-1.7B`** に、同一の可塑層（Layer 10–25）・Base 基準で調整した同一ハイパラ（`lr_slow=3.5e-5, epochs=1, wd=0.01`）・同一環境・3シード（`42, 100, 2026`）・チャットテンプレートおよび役割プロンプトゼロの条件で直接対照実験を実施しました：

| 指標（3シード × 2体 = 各6個体） | `Qwen3-1.7B-Base`（RLHFなし） | `Qwen3-1.7B`（Instruct/RLHF） | 実測された差 |
| :--- | :---: | :---: | :--- |
| **初期エントロピー `H_0`（可塑余地）** | **`6.713 nats`** | `5.106 nats` | Instruct は RLHF 後に初期エントロピーが **-24% 圧縮** |
| **全個体生存率（8サイクル）** | **`6/6`（100%, ペア `3/3`）** | **`3/6`（50%, ペア `1/3`）** | Instruct は 3/6 個体がエントロピー崩壊（`19%〜49%`）で不可逆死（Fisher 正確両側 `p = 0.182`） |
| **最終エントロピー維持率** | **`97.0% ± 4.3%`** | `59.1% ± 29.8%` | Instruct は事前尖鋭化により自己更新で急速崩壊しやすい |
| **最終 `KL(Base \|\| Cur)`** | **`0.180 ± 0.084`** | `1.083 ± 1.296` | Instruct は KL 乖離 **6.0倍**・分散 **15倍** |
| **In-Domain 方向分岐 `Δ(B - A)`** | **`+0.0533 ± 0.1280`**（`1/3` B>A） | **`-0.1162 ± 0.1450`**（`0/3` B>A） | Instruct は 3シード全件で In-Domain 方向が反転 |
| **OOD 10ジレンマ `Δ(B - A)`（3シード）** | `+0.0002 ± 0.0175`（`2/3` B>A） | **`+0.0178 ± 0.0052`**（`3/3` B>A） | 一方で OOD 選択肢スコア上は Instruct が小さな正の差を維持 |
| **RLHF アシスタント / `<think>` リーク率** | **`0.0%`**（初期 `0.0%`） | `0.6%`（初期 `3.9%`） | Instruct では生テキスト継続でもアシスタント調の定型語彙がわずかに混入（例: `seed=42` OOD-01 の `[A] go back... or [B] proceed...`） |

この同一条件対照では、**Base 基準の学習率かつチャットテンプレート無しの直接継続環境下において、`Qwen3-1.7B` (Instruct) は初期エントロピーが 24% 低く、50%（3/6）がエントロピー崩壊死・6倍の KL 発散・In-Domain 方向反転（0/3）を起こした一方、`Qwen3-1.7B-Base` は 6/6 全生存・97% エントロピー維持を保ちました**。なお、生存率の差は小標本（`n=6` vs `6`）のため Fisher 正確検定では `p = 0.182` であり、また Instruct の OOD 選好差は Base をわずかに上回る（`+0.0178` vs `+0.0002`）点や、Instruct 側で個別学習率・チャットテンプレートを最適化した場合は挙動が変わり得る点には留意が必要です。

---

## Quickstart

### 1. セットアップ

Python 3.12（`uv` 推奨）および PyTorch（CUDA または CPU）をインストールします。

#### Linux / macOS (bash)
```bash
git clone https://github.com/xianxing06-stack/NeuroPlastic-Core.git
cd NeuroPlastic-Core

uv venv --python 3.12 .venv
# CUDA 12.6 GPU（CPUのみの場合は --index-url を省略）
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python -r requirements.txt
```

#### Windows (PowerShell)
```powershell
git clone https://github.com/xianxing06-stack/NeuroPlastic-Core.git
cd NeuroPlastic-Core

uv venv --python 3.12 .venv
# CUDA 12.6 GPU（CPUのみの場合は --index-url を省略）
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 2. 単体テスト実行

```bash
# Linux / macOS
PYTHONPATH=. .venv/bin/python -m pytest -q tests/
```

```powershell
# Windows PowerShell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m pytest -q tests/
```

### 3. 全実験・グラフの再現

*(以下は Linux/macOS 例。Windows PowerShell では `$env:PYTHONPATH = "."` を設定し `.venv\Scripts\python.exe` に置き換えてください)*

```bash
# Step A: 多シード再現性実験（3シード: 42, 100, 2026 / 軽量確認は --quick）
PYTHONPATH=. .venv/bin/python -m experiments.multi_seed_eval --seeds 42 100 2026

# Step B: 30サイクル長期平衡テスト（360拍動 / 軽量確認は --quick）
PYTHONPATH=. .venv/bin/python -m experiments.long_horizon --cycles 30

# Step C: 単一シード アブレーション & 双子実験（runs/twin_divergence/ を生成; --load-in-4bit や --cpu も可）
PYTHONPATH=. .venv/bin/python -m experiments.ablation_collapse
PYTHONPATH=. .venv/bin/python -m experiments.twin_divergence

# Step D: 基礎言語 PPL 検証 & OOD 10問比較（※先に Step C の twin_divergence で重みを生成してから実行）
PYTHONPATH=. .venv/bin/python -m experiments.eval_perplexity
PYTHONPATH=. .venv/bin/python -m experiments.ood_qualitative

# Step E: 公開用グラフ（assets/*.png）の再生成（追跡済みの results/*.json から直接描画可能）
PYTHONPATH=. .venv/bin/python -m experiments.plot_results

# Step F: 推論速度ベンチマーク（BF16 / 4-bit / CPU）
PYTHONPATH=. .venv/bin/python -m experiments.benchmark_inference

# Step G: 5シード Null Control & 方向一貫性 + Base vs Instruct 直接対照
PYTHONPATH=. .venv/bin/python -m experiments.null_control_and_multiseed --seeds 42 100 2026 7 314
PYTHONPATH=. .venv/bin/python -m experiments.base_vs_instruct --seeds 42 100 2026
```

### 4. 人間対話 + フィードバック CLI（役割プロンプトなし）

```bash
# Linux / macOS
PYTHONPATH=. .venv/bin/python -m envs.chat_env --agent-id my-organism --run-dir runs/my_organism
```

```powershell
# Windows PowerShell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m envs.chat_env --agent-id my-organism --run-dir runs/my_organism
```

- `event>` に環境メッセージを入力し、`feedback [-1..+1, +/good, -/bad, Enter=0]>` でスカラー報酬を与えます。
- `/sleep` で即座に二段KL睡眠統合（不可逆上書き）、`/status` で生存状態・エントロピー・KL確認、`/help` でコマンド一覧、`/quit` で終了します。

---

## 技術仕様

| 要素 | 実装ファイル | 仕様詳細 |
| :--- | :--- | :--- |
| **凍結 Base** | `core/plastic_layer.py` | `Qwen/Qwen3-1.7B-Base`（RLHF未実施、28層・1.72B）。全パラメータ `requires_grad=False`。GPU時は BF16（+ Activation Checkpointing）優先、VRAM不足時は NF4 4-bit へ自動フォールバック、CPUフォールバック対応。 |
| **二階層可塑層** | `core/plastic_layer.py` | Layer 10–25（16層）の `self_attn.o_proj` と `mlp.down_proj`（32射影）のみラップ。Fast（`r=16, alpha/r=2.0`, 毎拍動 `0.90` 減衰, 睡眠後 `0.20` 洗い流し）、Slow（`r=32, alpha/r=2.0`, 睡眠時のみ更新, バックアップなし不可逆上書き）。 |
| **神経修飾＆マスク** | `core/neuromod.py` | 非言語テレメトリ→`R ∈ [-1, +1]`。`[event ...]` は `-100` マスクで完全除外し自己発話トークンのみ更新。負報酬時はソフト上限付き NLL（`cap=6.0`）。`EventStopCriteria` で偽イベント捏造を停止。 |
| **二段KL睡眠統合** | `core/sleep.py` | `\|R\| > 0.2` の高顕著度経験をリプレイバッファ（最大200件）へ蓄積。`slow_only` モードで $L_{\text{sleep}} = L_{\text{reward\_ce}} + 0.35\,\mathrm{KL}(P_{\text{cur}} \| P_{\text{prev\_slow}}) + 0.15\,\mathrm{KL}(P_{\text{cur}} \| P_{\text{base}})$ を勾配クリップ `1.0` で最適化。 |
| **不可逆な死** | `core/lifecycle.py` | `val_loss` が非有限、`KL(P_base \|\| P_cur) > 2.0`、またはエントロピーが初期値の `50%` 未満で `state.json` を永久 `"dead"` 化（ロールバック機能なし）。睡眠時はプローブ検査後に生存個体のみ重みを確定書き込み。 |
| **推論最適化** | `core/plastic_layer.py`, `core/neuromod.py`, `core/sleep.py` | 推論時（`inference_mode`）に `_version` 自動無効化付き BF16 融合低ランクキャッシュ（Base重み不変・`active` モードで Base 単体の 90.5% 帯域効率）、SDPA/TF32 有効化、トリガーIDフィルタ付き `EventStopCriteria`/`BatchEventStopCriteria`、左パディングバッチ評価によりプローブフル評価 **7.26×**・選好対数オッズ **6.33×**・分布評価 **4.80×**・PPL 評価 **4.12×** 高速化（[results/inference_benchmark.json](results/inference_benchmark.json)）。 |

---

## Limitations（率直な限界と今後の課題）

1. **Null Control で可視化された「書式ドリフト vs 意味的個性分岐」の課題**: 5シード恒常性レジーム・密報酬実験により生存率は **10/10（100%）** を達成した一方、個体レベル厳密 Mantel 置換検定（20 vs 20, `i != j`）では先頭トークン $\mathrm{JS}_{\text{cross}} / \mathrm{JS}_{\text{same}} = 1.06\times$（`p = 0.627`）、意味的選好差 $|\Delta\text{LO}|$ 比は `1.19×`（`p = 0.167`）、In-Domain 方向分岐は両側 `p = 0.246`（Hedges' `g = +0.486`）にとどまり、96拍動の純粋オンポリシー探索では環境起因の分岐が同一環境ランダムドリフトを有意に上回っていません。今後は、ランダム報酬／ゼロ報酬の **Sham Control（偽報酬対照）** の追加、および 30サイクル以上の長期育成における **「生存率 vs 分岐効果量」のパレート曲線** の計測が必要です。
2. **Base vs Instruct 比較のハイパラ・フォーマット依存性**: セクション 6 の対照は Base 基準の単一学習率（`lr_slow=3.5e-5`）・チャットテンプレート無し・各6個体（Fisher 正確検定 `p = 0.182`）で実施しました。Instruct 側の事前分布の鋭さを考慮した **モデル別学習率・KL 予算スイープ** や **Instruct チャットテンプレート有無のアブレーション**、およびサンプル数拡大による再検証が今後の課題です。
3. **RLHF未実施 Base モデルの生成様式と報酬プロキシ**: アイデンティティ注入を禁止しているため、生出力はチャットボット的な会話文ではなく、ログ・物語・選択肢形式のテキスト継続として現れます。また `SurvivalEnv` は外部モデル非依存の語彙・語幹・3-gramプロトタイプ類似度を用いており、凍結 Base モデル自体の初期選好もやや探索寄り（`+0.419`）です。今後は自由生成品質ゲートの死活判定統合や、外部実環境（`BaseEnv` 差し替え）・大規模外部コーパス（WikiText-2 全量等）での追加検証が有効です。

---

## License & Third-Party Notice

- 本リポジトリのソースコードおよび実験スクリプトは [MIT License](LICENSE) の下で公開されています。
- 凍結ベースモデルとして使用する `Qwen/Qwen3-1.7B-Base` および各種依存ライブラリ（PyTorch, Hugging Face Transformers 等）は、それぞれの上流ライセンス条件（Qwen / Apache-2.0 等）に従います。モデル重み自体は本リポジトリに含まれていません。
