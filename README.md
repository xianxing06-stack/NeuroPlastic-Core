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

1. **多シードにおける方向分散と学習率感度**: 3シード実験（`lr_slow=8e-5`）では全シードで強い分布分岐（`JS = 0.240 ± 0.122`）とアブレーション優位性が再現した一方、行動選好対数オッズの方向差にはシード間分散（`+0.103 ± 0.346`, `seed=100` の Twin A が Cycle 5 で `KL=2.09` 到達により早期死亡）が見られました。長期平衡実験が示す通り、安定領域は `lr_slow` とシナプス恒常性（`weight_decay`）のバランスに強く依存します。
2. **RLHF未実施 Base モデルの生成様式**: アイデンティティ注入を禁止しているため、生出力はチャットボット的な会話文ではなく、ログ・物語・選択肢形式のテキスト継続として現れます。分布指標（エントロピー / KL）と自由生成の文体的自然さの間にはギャップがあり、今後は自由生成品質ゲートを死活判定に統合する余地があります。
3. **同一環境対照群（Null Control）と環境報酬プロキシ**: `SurvivalEnv` は軽量な語彙ベース行動軸スコアを用いており、Base モデル自体の事前バイアス（`+0.424`）が存在します。将来は同一環境ペア（Env A vs Env A）の Null Control や外部実環境（`BaseEnv` 差し替え）でのさらなる検証が有効です。

---

## License & Third-Party Notice

- 本リポジトリのソースコードおよび実験スクリプトは [MIT License](LICENSE) の下で公開されています。
- 凍結ベースモデルとして使用する `Qwen/Qwen3-1.7B-Base` および各種依存ライブラリ（PyTorch, Hugging Face Transformers 等）は、それぞれの上流ライセンス条件（Qwen / Apache-2.0 等）に従います。モデル重み自体は本リポジトリに含まれていません。
