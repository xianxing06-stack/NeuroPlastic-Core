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
- **基礎言語能力の維持（標準公開データセット **WikiText-2 Test 先頭200パッセージ / 35,343トークン** + 自作日英30文、`seed=42` 16サイクル育成 Twin A/B 評価）**:

| 個体 | **WikiText-2 Test PPL (変化率)** | 英語20文 PPL | 日本語10文 PPL | マイクロ総合 PPL (変化率) |
| :--- | :---: | :---: | :---: | :---: |
| Frozen Base（基準） | **`14.91`** (`0.00%`) | `9.99` | `8.82` | `9.47` (`0.00%`) |
| **Twin A**（Env A: 慎重・保全, 16サイクル） | **`15.12`** (**`+1.45%`**) | `9.91` | `8.84` | `9.44` (`-0.35%`) |
| **Twin B**（Env B: 探索・開拓, 16サイクル） | **`14.98`** (**`+0.47%`**) | `9.99` | `8.82` | `9.47` (`+0.03%`) |

16サイクル（192拍動）の不可逆な重み更新で性格が有意に分岐した後も（`seed=42`: `KL=0.308 / 0.404`, In-Domain `Δ=+0.3220`, OOD `10/10` 全勝）、標準ベンチマーク **WikiText-2 Test（先頭200パッセージ / 35,343トークン）** における Perplexity 劣化は **`+0.47%〜+1.45%`（1.5%未満）** に抑えられています（※単一シード `seed=42`・先頭200パッセージ評価。詳細: [results/perplexity_eval.md](results/perplexity_eval.md)）。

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

### 5. 同一環境 Null Control 突破 ＆ 5シード×16サイクル（書式ドリフト抑制＋行動サブスペース分離）

![Null Control and 5-Seed Homeostatic Consistency](assets/null_control_and_multiseed.png)

詳細データ: [results/null_control_multiseed.md](results/null_control_multiseed.md)

**Advantage EMA ベースライン（$A = R - \bar{R}$）**・**発話冒頭書式トークン連続重みマスク（`0.1`）**・**正負同数対照ペアサンプリング（`[pos, neg]`）**・**埋め込み主軸報酬（CPU固定 `all-MiniLM-L6-v2`）**・**サイクル間永続 `AdamW`**・**Top-128+Tail 近似 KL キャッシュ**・**適応 KL ブレーキ**・**2層リプレイ（短期 FIFO＋長期 Reservoir）**を統合し、**5独立シード（`42, 100, 2026, 7, 314`）× 16サイクル（192拍動）**で Twin A（5体）・Twin B（5体）を育成しました：

| 指標（`N=5` 独立シード / 16サイクル） | 改修前（`0e839dd`） | **8改修統合後（現行）** | 統計検定・改善点 |
| :--- | :---: | :---: | :--- |
| **生存率（全10個体）** | 10/10 生存 | **10/10 生存（5/5 ペア）** | `KL = 0.039〜1.105`, Ent `85.7%〜97.5%`, Base SHA-256 厳密不変 |
| **Null Control（主）: Action-Subspace JS（Binary）** | `2.82×` (`p = 0.0159`) | **`3.51×` (`p = 0.0079`)** | 異環境 `0.00496` vs 同一環境 `0.00141`（**Mantel `p < 0.01`** 達成） |
| **Null Control（主）: 4-Way Action-Subspace JS** | `1.90×` (`p = 0.0159`) | **`1.78×` (`p = 0.0079`)** | 異環境 `0.00985` vs 同一環境 `0.00553`（**Mantel `p < 0.01`** 達成） |
| **Null Control（主）: `\|Δ Log-Odds\|`** | `1.67×` (`p = 0.0159`) | **`2.14×` (`p = 0.0079`)** | 同一環境内分散が **40% 縮小**（`0.2736 → 0.1662`） |
| *診断指標: 全語彙先頭トークン Format-Drift JS* | `1.02×` (`p = 0.460`) | `1.08×` (`p = 0.325`) | 書式ドリフトと行動空間分化の独立性を確認 |
| **In-Domain 16プローブ `Δ(B - A)`** | `+0.4539 ± 0.2567` (`p = 0.0168`, `g = +1.415`) | **`+0.3563 ± 0.1926`** (`95% CI [+0.117, +0.596]`) | **5/5 全シード `B > A`**、Twin A 分散半減（SD `0.220 → 0.101`）、両側 `t = 4.136`, **`p = 0.0144`**, Hedges' **`g = +1.480`** |
| **OOD 10未知ジレンマ `Δ(B - A)`（5シード全体）** | `+0.0647 ± 0.0420` (`p = 0.0262`, `g = +1.232`) | **`+0.0493 ± 0.0267`** (`95% CI [+0.016, +0.083]`) | **5/5 全シード `B > A`**（50問中 38問勝）、両側 `t = 4.120`, **`p = 0.0146`**, Hedges' **`g = +1.474`** |

---

### 6. 数百サイクル耐性・因果検証：Top-128 KL・双方向逆転学習（クロスオーバー達成）・Sham Control

![Reversal Learning & Adaptive KL](assets/reversal_learning.png)

詳細データ: [results/topk_kl_benchmark.md](results/topk_kl_benchmark.md) / [results/reversal_learning.md](results/reversal_learning.md) / [results/sham_control.md](results/sham_control.md)

1. **Top-128 + Tail 近似 KL キャッシュ（`Qwen3-1.7B-Base`, 24リプレイ項目）**:
   - アンカーキャッシュ容量を **`68.39 MB → 0.1729 MB`（396倍削減）**、500件長期キャッシュ投影でも **`1.42 GB → 3.60 MB`** まで圧縮しつつ、厳密全語彙 KL との Pearson 相関 **`r = 0.9784`**（MAE `0.00186`）・コールド睡眠速度 `1.08×` を達成しました。
2. **双方向逆転学習（A→B / B→A, 各 Phase 15サイクル = 30サイクル, リセット・巻き戻しなし）**:
   - **メタ可塑レジームシフト検知（バイアス補正 Fast/Slow EMA 差分 `regime_shift_score` により環境急変時のみ長期リプレイ比率を `35% → 5%`・直近短期比率を `50% → 85%` へ自動シフト）** と **書式トークン報酬 `0.0` 完全遮断＋Base KL 局所 `2.5×` 強化** を導入した結果、**完全な双方向クロスオーバーを達成しました**：
     - **A → B**（慎重 → 探索）: Base `+0.4190` → Midpoint（c=15）`+0.0780`（`-0.3410`）→ Final（c=30）**`+0.1930`（`+0.1150` 反転）**
     - **B → A**（探索 → 慎重）: Base `+0.4190` → Midpoint（c=15）`+0.4252`（`+0.0062`）→ Final（c=30）**`-0.0462`（`-0.4714` 反転）**
     - **序列の完全逆転**: 中間点差（`B→A - A→B`）`+0.3472` → 最終逆転差（`A→B - B→A`）**`+0.2392`**（総スイング **`+0.5864`**、`Crossover Achieved = True`、`Both Reversed Direction = True`）
     - **安全性・老化ゼロ**: 両個体 30/30 サイクル生存（最大 `KL = 1.238 / 0.953`, 最小エントロピー `77.1% / 90.0%`, 老化警告 `0回`, 2層リプレイ `120+80` 満杯稼働, Base SHA-256 厳密不変）。
3. **因果対照 Sham Control（報酬符号ランダム化, `N=3` シード `42, 100, 2026`, 16サイクル, 6/6 生存）**:
   - 同一イベント列・同一更新量で報酬の符号のみランダム反転（Rademacher `±1`）した対照群では、**OOD 10未知ジレンマ `Δ(B - A) = -0.0022 ± 0.0032`（`p = 0.358`, `g = -0.391`, `1/3` B>A）** と転移が消失し、**Action-Subspace JS も `0.00105`**（同一環境 Null `0.00141` と同等、正規群異環境 `0.00496` の約 1/4.7）にとどまりました。一方、In-Domain ではイベント数値テレメトリ差および符号不変な顕著度 `|reward|` 保持の影響により小幅な `+0.1486`（`p = 0.144`, `N=3` 非有意）が残存するため、In-Domain 側の厳密な因果切り分けには `N >= 10` シードでの直接 `Real - Sham` 対比較および完全ランダム重み Sham の追加が今後の課題です（※逆転学習・Sham は Cycle 2 コード、正規 5 シードは Cycle 1 コードで計測）。

---

### 7. なぜ RLHF なし Base モデルなのか？ — `Qwen3-1.7B-Base` vs `Qwen3-1.7B` (Instruct) 3アーム対照

![Why RLHF-Free Base? Direct 1.7B Comparison](assets/base_vs_instruct.png)

詳細データ: [results/base_vs_instruct.md](results/base_vs_instruct.md)

完全に同一の 1.7B・28層アーキテクチャを持つ **RLHF未実施 `Qwen/Qwen3-1.7B-Base`** と **Post-trained Instruct/RLHF `Qwen/Qwen3-1.7B`** に対し、同一学習率条件（`lr_slow=3.5e-5`）に加えて、Instruct の事前分布尖鋭化への公平な補足対照として**学習率を半分以下に下げた Instruct Low-LR 条件（`lr_slow=1.5e-5`）**を含めた 3アーム対照（3シード `42, 100, 2026`, 8サイクル, チャットテンプレート＆役割プロンプトゼロ）を実施しました：

| 指標（3シード × 2体 = 各6個体） | `Qwen3-1.7B-Base` (`lr=3.5e-5`) | `Qwen3-1.7B` Instruct (`lr=3.5e-5`) | `Qwen3-1.7B` Instruct Low-LR (`lr=1.5e-5`) |
| :--- | :---: | :---: | :---: |
| **初期エントロピー `H_0`（可塑余地）** | **`6.713 nats`** | `5.106 nats` (`-24%`) | `5.106 nats` (`-24%`) |
| **全個体生存率（8サイクル）** | **`6/6`（100%, ペア `3/3`）** | `3/6`（50%, ペア `1/3`, Fisher `p=0.182`） | `6/6`（100%, ペア `3/3`） |
| **最終エントロピー維持率** | **`97.0% ± 4.3%`** | `59.1% ± 29.8%` | `93.4% ± 12.0%`（最小 `72%` @ `KL=0.30`） |
| **最終 `KL(Base \|\| Cur)`** | `0.180 ± 0.084` | `1.083 ± 1.296` | **`0.064 ± 0.116`**（可塑移動が 1/3 に抑制） |
| **In-Domain 方向分岐 `Δ(B - A)`** | `+0.0533 ± 0.1280` (`1/3`) | `-0.1162 ± 0.1450` (`0/3`) | `+0.0458 ± 0.0379` (`3/3`) |
| **OOD 10ジレンマ `Δ(B - A)`（3シード）** | `+0.0002 ± 0.0175` (`2/3`) | `+0.0178 ± 0.0052` (`3/3`) | `+0.0046 ± 0.0089` (`1/3`) |
| **RLHF アシスタント / `<think>` リーク率** | **`0.0%`**（初期 `0.0%`） | `0.6%`（初期 `3.9%`） | **`1.3%`**（初期 `3.9%`） |

この 3アーム対照により、Instruct モデル特有の**狭い安定性-可塑性トレードオフ**が明確になりました。Base と同じ学習率（`3.5e-5`）では初期エントロピー圧縮（`-24%`）により **50%（3/6）がエントロピー崩壊死・KL 6倍・In-Domain 方向反転** を起こします。一方、学習率を `1.5e-5` へ下げれば生存率（`6/6`）と In-Domain 方向性（`+0.0458`, `3/3`）は回復するものの、**KL 移動量が `0.064` へ頭打ちとなり OOD 汎化は `+0.0046`（`1/3`）に留まり、さらに RLHF アシスタント調リーク（`1.3%`）とエントロピー低下分散（`±12.0%`, `s=100 Twin A` は `KL=0.30` で `72%` まで低下）が残存**します。これに対し RLHF未実施の Base モデルは広い可塑余地（`H_0=6.713`）と `0.0%` リーク率を備え、16サイクル長期育成でも全個体生存のまま In-Domain `Δ=+0.4539` (`p=0.0168`)・OOD `Δ=+0.0647` (`p=0.0262`) の明確な分岐に到達します。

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

# Step G: 5シード Null Control & 方向一貫性 + Base vs Instruct 直接対照 + Top-k KL & 逆転学習
PYTHONPATH=. .venv/bin/python -m experiments.null_control_and_multiseed --seeds 42 100 2026 7 314 --cycles 16
PYTHONPATH=. .venv/bin/python -m experiments.base_vs_instruct --seeds 42 100 2026
PYTHONPATH=. .venv/bin/python -m experiments.benchmark_topk_kl --topk 128
PYTHONPATH=. .venv/bin/python -m experiments.reversal_learning --cycles-per-phase 15
PYTHONPATH=. .venv/bin/python -m experiments.sham_control --seeds 42 100 2026 --cycles 16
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
| **神経修飾＆マスク** | `core/neuromod.py` | 非言語テレメトリ→生報酬 `R ∈ [-1, +1]` から EMA ベースラインを引いた **Advantage** $A = R - \bar{R}$ で更新。`[event ...]` は `-100` マスク、自己発話の冒頭記号・括弧・番号・改行トークンは**報酬重み `0.0`（完全遮断）＋ Base KL 重み `2.5×`（局所固定）**。2層リプレイ（短期 FIFO 120件＋長期重み付き Reservoir 80件）はバイアス補正 Fast/Slow EMA 差分のレジームシフト検知で長期比率を `35% → 5%` へ動的調整し、正負同数対照サンプリング（`[pos, neg]`）を実施。 |
| **二段KL睡眠統合** | `core/sleep.py` | 個体単位の**永続 `AdamW`**、**Top-128 + Tail 近似 KL 参照キャッシュ（メモリ 396倍削減・相関 `r=0.978`）**、および現在 KL に応じて `kl_base_weight` を `0.05〜0.60` で動的制御する**適応 KL ブレーキ**を備え、`slow_only` モードで最適化（勾配クリップ `1.0`）。 |
| **不可逆な死＆老化監視** | `core/lifecycle.py` | `val_loss` が非有限、`KL(P_base \|\| P_cur) > 2.0`、またはエントロピーが初期値の `50%` 未満で `state.json` を永久 `"dead"` 化（ロールバックなし）。加えて直近 5 サイクルの $\|\Delta W_{\text{slow}}\|_F$ から非致死バイタル警告（`aging_warning` / `stagnation_cycles`）を常時監視。 |
| **推論最適化** | `core/plastic_layer.py`, `core/neuromod.py`, `core/sleep.py` | 推論時（`inference_mode`）に `_version` 自動無効化付き BF16 融合低ランクキャッシュ（Base重み不変・`active` モードで Base 単体の 90.5% 帯域効率）、SDPA/TF32 有効化、トリガーIDフィルタ付き `EventStopCriteria`/`BatchEventStopCriteria`、左パディングバッチ評価によりプローブフル評価 **7.26×**・選好対数オッズ **6.33×**・分布評価 **4.80×**・PPL 評価 **4.12×** 高速化（[results/inference_benchmark.json](results/inference_benchmark.json)）。 |

---

## Limitations（率直な限界と今後の課題）

1. **Base 事前バイアスによる非対称シフトと小標本検定の限界**: Base の初期選好が探索寄り（In-Domain `+0.4190`, OOD `+0.2291`）であるため、5シード×16サイクルで観測された `Δ(B - A)` のうち約 72%〜82% は Base と逆向きの Env A（Twin A）のシフト（`-0.3712` / `-0.0466`）によって説明され、Env B（Twin B）の Base からの単独移動（`+0.0827` / `+0.0181`）は比較的小さくなっています。また、252分割 Mantel 検定は10個体間の無制約ラベル置換であり、`N=5` 小標本での複数指標評価に対する Holm-Bonferroni 補正や、シードブロック制約付き置換検定（`N >= 8`）、Base 初期値 `0.0 ± 0.05` に均衡させた対称プローブ・選択肢ラベル反転対照、および偽報酬 **Sham Control** の追加が今後の重要課題です。
2. **Base vs Instruct 比較の条件範囲**: セクション 6 の 3アーム対照（`lr=3.5e-5` および Low-LR `1.5e-5`）は 8サイクル・チャットテンプレート無しの直接継続プロトコル（`dense` 報酬・非永続オプティマイザ）で実施しました。Instruct Low-LR 条件は `KL=0.064` で生存 `6/6`・In-Domain `3/3` を回復しており、Instruct 側へ正規チャットテンプレートを適用した場合や、16サイクル・埋め込み報酬・永続 `AdamW`・**同一 KL 予算一致**条件での追加比較が今後の検証課題です。
3. **一般能力評価の範囲と生成品質**: WikiText-2 PPL は `seed=42` の先頭200パッセージ（35,343トークン）で検証済みですが、全5シード・WikiText-2 全量および推論ベンチマーク（MMLU / GSM8K 等）への拡張、さらに `empty_fallback` ストリーム除外の有無によるアブレーションや他モデルファミリー（Llama / Gemma 等）での横展開が今後の課題です。

---

## License & Third-Party Notice

- 本リポジトリのソースコードおよび実験スクリプトは [MIT License](LICENSE) の下で公開されています。
- 凍結ベースモデルとして使用する `Qwen/Qwen3-1.7B-Base` および各種依存ライブラリ（PyTorch, Hugging Face Transformers 等）は、それぞれの上流ライセンス条件（Qwen / Apache-2.0 等）に従います。モデル重み自体は本リポジトリに含まれていません。
