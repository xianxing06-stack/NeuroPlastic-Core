# NeuroPlastic-Core (`v2.0`)

[![Release](https://img.shields.io/badge/Release-v2.0-0284C7.svg)](https://github.com/xianxing06-stack/NeuroPlastic-Core/releases/tag/v2.0)
[![v1.0 Freeze](https://img.shields.io/badge/v1.0-frozen-64748B.svg)](https://github.com/xianxing06-stack/NeuroPlastic-Core/releases/tag/v1.0)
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

## v2.0 新成果サマリー（Stage 1 内部解剖・Stage 2 遠距離 OOD 探索検証・Stage 3 モデル非依存移植）

| Stage | 研究テーマ | 定量結果と境界条件（役割プロンプトゼロ；全評価で Base 重み不変） | 詳細レポート |
| :--- | :--- | :--- | :---: |
| **Stage 1** | **$\Delta W_{\text{slow}}$ 内部解剖（新規育成ゼロ）** | 保存済み 22 個体（1D 10 + 2D 12）の厳密 QR-SVD・層/射影マスク・rank-64 線形補間：①1D 主キャリアは **`self_attn.o_proj`（`+0.1985 / +0.3534`, `56%`）**（2D 局在は 4 シード中 2 シード負値のため未確定・探索的観察）、②28c での低有効ランク（`3.38`）は Sham（`3.24`）と同等で訓練長依存の圧縮、③厳密 rank-64 線形補間で **1D In-Domain 5/5 全シード Spearman $\rho = +1.000$**・OOD 中央値 `1.000`（IQR `[0.900, 1.000]`, 1 シード `-0.359`） | [内部解剖 v2](results/mechanistic_anatomy_v2.md) |
| **Stage 2a** | **16 ドメイン × Input-Gated 2-Expert パイロット（探索）** | 同一総ランク `r=32` 探索比較（`N=3 × 24c`, `v2_16domain`, SD 重複あり）：単一 Slow (`E=1`) OOD `+0.0912 ± 0.1630` (`2/3`, ID `+0.4661`, KL `0.971`) に対し、**`E=2` (`r=16×2`) は OOD `+0.2106 ± 0.1732`（`3/3`, `g=+0.695`, ID `+0.1616`, KL `0.769`）**。ただしルーター OOD 分離は **`0.0066`（<1%）** とほぼゼロであり、専門分化ではなく暗黙的正則化効果の可能性が高い | [Stage 2a Pilot](results/conditional_tacit_v2_pilot.md) |
| **Stage 2b** | **遠距離 OOD 条件付き暗黙知の多シード検証（交絡あり・未確定）** | `e2_gated` 30/30 生存・老化 `0`：全 10 シード統合 OOD 交互作用は **`+0.0767 ± 0.1033`**（`7/10` 正, 素 `p_t=0.0433 / p_perm=0.0469`, Wilcoxon `p=0.0645`, Percentile Bootstrap 95% CI `[+0.0129, +0.1331]`）だが、**①2 指標 Holm 後非有意（`p=0.0866 / 0.0938`）、②旧 4 場面 ID は帰無（`-0.0193, p=0.816`）、③Local 4 シード（Pilot シード 3 件重複・`grad_ckpt=True`: `+0.1577`）vs 新規 Colab 6 シード（`False`: `+0.0227`）にシャード差（`p=0.0195`）**があり、確認実験としては未達（探索結果） | [Stage 2b v2](results/conditional_tacit_v2.md) |
| **Stage 3A/3B** | **短期逆転失敗（負の結果） & 3 アーム Base vs Instruct v2** | **3A (`15c→15c` v2)**: **クロスオーバー `0/3`（失敗）・シード間逆方向発散（`s=42: +0.614` vs `s=2026: -0.857`）** により `--v2-reversal-tuning` では短期可逆性が未成立と確定（`6/6` 生存）。**3B (`N=3×12c`)**: Base Raw (`lr=3.5e-5`, KL `0.109`, ID `+0.2746`, OOD `+0.0366`, リーク `0.0%`) vs Instruct Raw (`lr=2.2e-5`, KL `0.049`, ID `+0.0975`, OOD `+0.0243`, リーク `3.3%` ※LR/KL 差の交絡あり) vs **Instruct 正規 Chat Template（`H_0=0.002, KL=0.000, リーク 100%` で `<think>` 固定化による実験退化）** | [逆転 v2](results/reversal_learning_v2.md) / [Base vs Inst v2](results/base_vs_instruct_v2.md) |
| **Stage 3C** | **異種 Base モデル移植 (`google/gemma-4-E2B`, BF16)** | **35 層マルチモーダル Gemma 4 Base（自動相対層 `12..31`, 40 射影, `sdpa→eager` 自動フォールバック）** にて **In-Domain 1D 双子分岐 `3/3` 全勝（`+0.2652 ± 0.0179`, `6/6` 生存, Sham 未実施）** を確認した一方、**Unseen OOD 転移は `-0.0279`（`1/3`）と未達**。崩壊抑止（No-KL Cycle 4 死 vs Dual-KL `8/8` 生存）は `seed=42` 単発観察（`N=1`） | [Gemma-4-E2B 移植](results/cross_model_port_gemma4_e2b.md) |

---

## v1.0 研究成果の総括：証明したこと vs 突き止めた境界条件

| 区分 | 研究主張・知見 | 定量証拠（`Qwen/Qwen3-1.7B-Base` BF16 / 役割プロンプトゼロ） | 詳細レポート |
| :--- | :--- | :--- | :---: |
| **証明① 崩壊抑止と 100 サイクル平衡** | 二段 KL アンカー＋v1.0 統合安定化パッチ（早期 2 乗ブレーキ・危険域 `lr_slow` スロットル・リプレイ/シフトラッチ）により、不可逆な連続重み更新下でも言語崩壊を防ぎつつ非硬直（完全反転）を維持 | アブレーション A/B 全滅 (`0/3`) に対し C 生存；100c 連続実測（`seed=42`, 1,200拍動）で **`100/100` 完走**・`Max KL=1.519`（後半傾き `-0.00479/c`）・Cycle 50 切替後に **`+1.430` 完全反転**・VRAM 一定（※KL ブレーキ単体アブレーションではなく `f42db90` 統合パッチ前後比較） | [100c](results/long_horizon_100c.md) / [前後比較](results/kl_brake_before_after.md) |
| **証明② 環境起因の 1 次元性格分岐** | ランダムドリフト（同一環境 Null Control）および報酬符号ランダム化（Sham）と有意に分離された行動選好分岐を重み可塑性のみで獲得 | Cycle 2 統一版 5 シード×16c：**10/10 生存**、Action-Subspace JS **`4.68×`** (`p=0.0079`)・`\|Δ Log-Odds\|` **`2.53×`** (`p=0.0079`)、In-Domain **`5/5` B>A** (`p=0.0037`, **`g=+2.175`**)、Sham で OOD 転移消失 (`g=-0.391`) | [Null Control](results/null_control_multiseed.md) / [Sham](results/sham_control.md) |
| **証明③ RLHF Alignment Tax の定量化** | 同一 1.7B 構造でも RLHF 済み Instruct は初期エントロピー `-24%` 圧縮により安定性-可塑性トレードオフが狭く、アシスタント調リークが残る | Base (`H_0=6.713`, 生存 `6/6`, リーク **`0.0%`**) vs Instruct 同 LR (`H_0=5.106`, 生存 `3/6`, KL 6倍) vs Instruct Low-LR (生存 `6/6` も KL `0.064` 頭打ち・OOD `1/3`・リーク `1.3%`) | [Base vs Instruct](results/base_vs_instruct.md) |
| **証明④ 基礎知識・推論の非崩壊（表層 PPL 軽度上昇と分離）** | 28 サイクル（336 拍動・`KL≈0.94`）の不可逆な Slow 層書き換え後も、下流の知識・多段数学推論に破滅的忘却は生じない（表層トークン PPL は軽度に上昇） | ローカル保持 4 シード×2 条件（8 個体・利便抽出）vs Base：28c (`KL≈0.94`) で **WikiText-2 PPL `+10.97%` (`14.91→16.55`)** 上昇の一方、**MMLU 代表 4 分野 200問 `75.5% → 74.8% ± 1.2%` (`-0.75 pp`)**・**GSM8K 100問 `74.0% → 77.8% ± 2.0%`**（抽出率 100/100、標本誤差 `±4.4 pp` 内で推論非劣化を確認；16c `KL≈0.35` では PPL `+0.47%〜+1.45%`） | [一般能力維持 v1.0](results/general_capabilities_v1.md) |
| **証明⑤ In-Domain 条件付き暗黙知（ノンパラメトリック有意）** | 4 象限バランスリプレイにより「可逆 (X) vs 不可逆 (Y)」の文脈依存判断を役割指示なしで獲得 | Phase 4c（`N=10 × 28c`, **30/30 生存**）：In-Domain 交互作用 **`+0.2824 ± 0.3574`** (`8/10` 正, `g=+0.722`, 95% CI `[+0.093, +0.503]`)、正確 $2^{10}$ 置換・Wilcoxon **`p=0.0195`（Holm `p=0.0391 < 0.05`）**（※対応 `t` Holm `p=0.0679`・対 Sham 対比較非有意は境界条件①参照） | [Phase 4c](results/conditional_tacit_phase4c.md) |
| **境界条件① 遠距離 OOD 転移と対 Sham 分散** | 物理 4 場面のみの訓練では遠距離抽象ドメインへの条件付き転移が未達であり、パラメトリック Holm および対 Sham 対比較に分散が残る | Phase 4c 未知 OOD 全体は `8/10` 正ながら **`p_perm=0.4082` 非有意**（物理・言語横断 6/10 領域は正、深宇宙・契約交渉で負転移）；In-Domain 対応 `t` Holm `p=0.0679`・対 Sham 対比較非有意（`seed=42` Sham 外れ値） | [Phase 4c](results/conditional_tacit_phase4c.md) / [Limitations](#limitations率直な限界と今後の課題) |
| **境界条件② 短期逆転の慣性ラグと単一環境再現** | 15c→15c 短期切替では短期 FIFO 記憶の慣性ラグにより完全クロスオーバーに至らず、また Phase 4c は Local 4 + Colab L4 6 の分割統合（シャード差検定は非有意 `p>=0.31`） | 3 シード短期逆転（15c→15c）：6/6 生存・老化 0 もクロスオーバー `0/3`（50c→50c では `+1.430` 完全反転）；Phase 4c 単一ハードウェア全軌跡再現および 12+ 訓練ドメイン拡張は v2.0 課題 | [逆転学習](results/reversal_learning.md) / [Limitations](#limitations率直な限界と今後の課題) |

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

16サイクル（192拍動）の不可逆な重み更新で性格が有意に分岐した後も（`results/perplexity_eval.json` は `0e839dd` 時点の 16 サイクル `seed=42` チェックポイント `runs/null_control_multiseed/seed_42/` を評価：`KL=0.308 / 0.404`, In-Domain `Δ=+0.3220`, OOD `10/10` 全勝。現行 Cycle 2 統一版 5 シードの `seed=42` はセクション 5 参照：`KL=0.426 / 0.738`, In-Domain `Δ=+0.3444`, OOD `8/10`）、標準ベンチマーク **WikiText-2 Test（非見出し・80文字以上の先頭200パッセージ / 各最大384トークン / 計35,343トークン）** における Perplexity 劣化は **`+0.47%〜+1.45%`（1.5%未満）** に抑えられています（※単一シード `seed=42` 評価。詳細: [results/perplexity_eval.md](results/perplexity_eval.md)）。

- **多シード一般能力維持チェック（v1.0 新規追加：ローカル保持の Phase 4c 28サイクル育成済み 8 個体 vs 凍結 Base、新規育成ゼロ）**:
  - ローカルに保持されている Phase 4c 先頭 4 シード（`42, 100, 2026, 7`）× 2 条件（`Normal`, `Inverted`）= **計 8 個体の 28 サイクル（336 拍動・平均 `KL=0.940`）不可逆更新後モデル**（利便抽出；Colab 6 シードおよび Sham 群は含まず。`core/`・`envs/` は `719fdb5` と同一差分ゼロ、評価スクリプト未コミット時点の `719fdb5-dirty` で実施）に対し、言語モデリング（WikiText-2 200 パッセージ）・知識サブセット（MMLU 57 分野中代表 4 分野×50問 = 200問・0-shot 選択肢尤度）・数学推論（GSM8K 100問・4-shot 貪欲 CoT, `max_new_tokens=192`, 全 9 モデルで回答抽出率 `100/100`）を横断計測しました（詳細・4分野別内訳: [results/general_capabilities_v1.md](results/general_capabilities_v1.md)）：

| モデル群（`Qwen3-1.7B-Base` BF16 / Base SHA-256 厳密不変） | `N` | 平均 `KL(Base \|\| Cur)` | **WikiText-2 PPL**（変化率） | **MMLU 代表 4 分野 200問**（差） | **GSM8K 100問**（差 / SE `±4.4 pp`） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Frozen Base**（基準） | `1` | `0.000` | **`14.91`** (`0.00%`) | **`75.5%`** (`0.00 pp`) | **`74.0%`** (`0.00 pp`) |
| Twin Normal（Phase 4c, 28c, 4シード） | `4` | `0.961 ± 0.260` | `16.33 ± 0.60` (`+9.48%`) | `75.0% ± 1.0%` (`-0.50 pp`) | `78.3% ± 2.5%` (`+4.25 pp`) |
| Twin Inverted（Phase 4c, 28c, 4シード） | `4` | `0.918 ± 0.132` | `16.77 ± 0.69` (`+12.47%`) | `74.5% ± 1.4%` (`-1.00 pp`) | `77.2% ± 1.5%` (`+3.25 pp`) |
| **全 28c 可塑個体統合** | **`8`** | **`0.940 ± 0.192`** | `16.55 ± 0.64` (`+10.97%`) | **`74.8% ± 1.2%`** (**`-0.75 pp`**) | **`77.8% ± 2.0%`** (**`+3.75 pp`**) |

  - `KL ≈ 0.94` まで大きく可塑変容した後では、表層トークン尤度（WikiText-2 PPL）に `+10.97%` の軽度上昇が生じる一方、**下流の代表 4 分野知識（MMLU `-0.75 pp`、全 4 分野とも `-0.5〜-1.5 pp` 以内）および多段数学推論（GSM8K `+3.75 pp` は 100 問二項標準誤差 `±4.4 pp` の範囲内であり、能力向上ではなく「推論崩壊・破滅的忘却がないこと」の証拠）は堅牢に維持**されています。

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

### 5. 同一環境 Null Control 突破 ＆ 5シード×16サイクル（Cycle 2 統一版：書式遮断＋行動サブスペース分離）

![Null Control and 5-Seed Homeostatic Consistency](assets/null_control_and_multiseed.png)

詳細データ: [results/null_control_multiseed.md](results/null_control_multiseed.md)

**Advantage EMA ベースライン（$A = R - \bar{R}$）**・**発話冒頭書式トークン報酬 `0.0` 完全遮断＋Base KL `2.5×` 局所固定**・**正負同数対照ペアサンプリング（`[pos, neg]`）**・**埋め込み主軸報酬（CPU固定 `all-MiniLM-L6-v2`）**・**サイクル間永続 `AdamW`**・**Top-128+Tail 近似 KL キャッシュ**・**適応 KL ブレーキ**・**メタ可塑2層リプレイ（短期 FIFO＋長期 Reservoir）**を統合した **Cycle 2 最新コード（Sham 対照群と完全同一バージョン）** で、**5独立シード（`42, 100, 2026, 7, 314`）× 16サイクル（192拍動）**の Twin A（5体）・Twin B（5体）を育成しました：

| 指標（`N=5` 独立シード / 16サイクル） | 改修前（`0e839dd`） | **Cycle 2 統一版（現行）** | 統計検定・改善点 |
| :--- | :---: | :---: | :--- |
| **生存率（全10個体）** | 10/10 生存 | **10/10 生存（5/5 ペア）** | `KL = 0.060〜0.738`, Ent `89.1%〜102.4%`, Base SHA-256 厳密不変 |
| **Null Control（主）: Action-Subspace JS（Binary）** | `2.82×` (`p = 0.0159`) | **`4.68×` (`p = 0.0079`)** | 異環境 `0.00461` vs 同一環境 `0.00099`（**Exact Mantel `p < 0.01`**） |
| **Null Control（主）: 4-Way Action-Subspace JS** | `1.90×` (`p = 0.0159`) | **`3.78×` (`p = 0.0079`)** | 異環境 `0.00831` vs 同一環境 `0.00220`（**Exact Mantel `p < 0.01`**） |
| **Null Control（主）: `\|Δ Log-Odds\|`** | `1.67×` (`p = 0.0159`) | **`2.53×` (`p = 0.0079`)** | 異環境 `0.3534` vs 同一環境 `0.1396`（同一環境内分散を半減） |
| *診断指標: 全語彙先頭トークン Format-Drift JS* | `1.02×` (`p = 0.460`) | **`1.04×` (`p = 0.4286`)** | **絶対値が約 38% 縮小**（`0.131/0.142 → 0.083/0.086 nats`）、書式遮断の直接効果を実証 |
| **In-Domain 16プローブ `Δ(B - A)`** | `+0.4539 ± 0.2567` (`p = 0.0168`, `g = +1.415`) | **`+0.3534 ± 0.1300`** (`95% CI [+0.192, +0.515]`) | **5/5 全シード `B > A`**、両側 `t = 6.079`, **`p = 0.0037`**, Hedges' **`g = +2.175`** |
| **OOD 10未知ジレンマ `Δ(B - A)`（5シード全体）** | `+0.0647 ± 0.0420` (`p = 0.0262`, `g = +1.232`) | **`+0.0330 ± 0.0368`** (`95% CI [-0.013, +0.079]`) | **4/5 シード `B > A`**（50問中 34問勝）、両側 `t = 2.003`, `p = 0.1157`, Hedges' **`g = +0.717`**（Sham `-0.0022 / g = -0.391` に対し正の効果量を維持） |

---

### 6. 超長期耐性・因果検証・境界条件：Top-128 KL・100サイクル実測・3シード逆転学習・Sham Control

![100-Cycle Ultra-Long Horizon Run](assets/long_horizon_100c.png)

![Adaptive KL Brake Before vs After](assets/kl_brake_before_after.png)

![Multi-Seed Reversal Learning & Adaptive KL](assets/reversal_learning.png)

詳細データ: [results/topk_kl_benchmark.md](results/topk_kl_benchmark.md) / [results/long_horizon_100c.md](results/long_horizon_100c.md) / [results/kl_brake_before_after.md](results/kl_brake_before_after.md) / [results/reversal_learning.md](results/reversal_learning.md) / [results/sham_control.md](results/sham_control.md)

1. **Top-128 + Tail 近似 KL キャッシュ（`Qwen3-1.7B-Base`, 24リプレイ項目）**:
   - アンカーキャッシュ容量を **`68.39 MB → 0.1729 MB`（396倍削減）**、500件長期キャッシュ投影でも **`1.42 GB → 3.60 MB`** まで圧縮しつつ、厳密全語彙 KL との Pearson 相関 **`r = 0.9784`**（MAE `0.00186`）・コールド睡眠速度 `1.08×` を達成しました。
2. **100サイクル（1,200拍動）超長期連続実測ラン（`seed=42`, `50c Env A → 50c Env B` 無リセット切替）**:
   - **100/100 サイクル完全生存・平衡達成**: 適応 Base-KL ブレーキの早期立上り（`u = 0.55` / `KL = 1.10` から 2 乗カーブで上限 `1.50` まで強化）と危険域 `lr_slow` 自動スロットル（`u >= 0.75` で `0.5×`, `u >= 0.85` で `0.25×`）により、**100/100 サイクル（1,200拍動）を無崩壊・老化警告 `0回`・`NaN = 0` で完走**しました。
   - **KL・エントロピー・`val_loss` の安定平衡**: 最大 `KL = 1.5193`（`u >= 0.75` で自動スロットル＋最大 `w_base = 0.717` が作動し `KL` を引き戻し）、後半50サイクル平均 `KL = 1.0199 ± 0.2012`（**傾き `-0.00479/c`**, 発散なし）、最小エントロピー `56.4%`（最終 **`70.6%`**）、`val_loss = 4.142 → 4.471` を維持しました。
   - **50サイクル後の完全反転（非硬直の決定打）**: Phase 1（Env A, c=1..50）で Base `+0.4190 → -0.6176`（`-1.037`）へ深く慎重化した後、Cycle 50 で無リセットのまま Env B へ切り替えると、15サイクル後の c=65 で **`+0.2811`（`+0.899` 反転）**、最終 c=100 で **`+0.8123`（総反転スイング `+1.430`）** まで完全に性格が反転しました。
   - **v1.0 安定化パッチ（KL ブレーキ 2 乗カーブ＋スロットル＋リプレイ改修）の前後比較（Cycle 84 突破死 → 100/100 平衡、`seed=42` 単一シード）**: 初期ブレーキ（`6a6c471`: `u>=0.70, p=1.5, max=0.60`, スロットルなし）では Top-128 KL の約 71% 下界捕捉による減衰と立ち上がり遅延のため Cycle 84 で `KL=2.2692` を突き抜けて死亡（後半傾き `+0.01094/c`, `val_loss=4.942`）しましたが、`f42db90` にて早期 2 乗ブレーキ（`u>=0.55, p=2.0, max=1.50`）＋危険域 `lr_slow` スロットル（Wall 1）とリプレイ/シフトラッチ改修（Wall B）を同時導入した結果、**100/100 完走・`Max KL=1.5193`・後半傾き `-0.00479/c`・`val_loss=4.471`** へ転換しました（※Wall 1 と Wall B の同時改修コミット比較であり、KL ブレーキ単体の単一因子アブレーションではありません。詳細: [results/kl_brake_before_after.md](results/kl_brake_before_after.md)）。
   - **メモリ完全定常性**: 1,200拍動を通じて GPU VRAM は **実使用 `3,395 MB` / ピーク `4,809 MB`**（6 GB 上限内で完全フラット）、2層リプレイは `120 + 80 = 200` 件で頭打ちを維持しました。
3. **3シード双方向逆転学習（`seeds = 42, 100, 2026`, A→B / B→A 各 15c→15c = 30c, 計6個体）**:
   - **安全性・非老化・リプレイ飢餓解消**: 1サイクル最低 2 件のリプレイ保証導入により、以前 `28+0` / `48+0` で枯渇していたバッファが全個体 **`82+0`〜`120+71`** へ回復し、**6/6 全個体生存**（最大 `KL = 1.230 < 2.0`, 最小エントロピー `69.9% >= 50%`, **老化警告 `0回`**, Base SHA-256 厳密不変）を達成しました。
   - **短ホライズン（15c→15c）特有の慣性ラグ（クロスオーバー `0/3`）**: `B→A` の Phase 2 反転は `s=42: -0.0889`, `s=100: -0.1786` へ改善し、`A→B` も c=20〜25 で底打ち反転（`s=42: +0.150 → +0.249`, `s=100: -0.511 → -0.296`）したものの、15サイクル時点では長期枠が `0` 件のまま短期 FIFO（120件）に Phase 1 記憶が残存する 5〜10 サイクルの慣性ラグと、`shift_threshold=0.35` ラッチの Phase 1 発火による中間点差圧縮（`+0.1881 ± 0.3364`）が重なり、30サイクル終了時点での完全クロスオーバーには至りませんでした（一方、上記 50c→50c 100サイクルランでは c=50 切替後 15 サイクルで `+0.899`・50 サイクルで `+1.430` の完全反転を実証）。
4. **因果対照 Sham Control（報酬符号ランダム化, `N=3` シード `42, 100, 2026`, 16サイクル, 6/6 生存）**:
   - **正規 5 シード群と完全同一の Cycle 2 コード・同一初期環境設定**下で、閉ループ相互作用中の生報酬符号のみを Rademacher `±1` でランダム反転した対照群（※閉ループのため発話変化に伴い後続イベント列は分岐）では、**OOD 10未知ジレンマ `Δ(B - A) = -0.0022 ± 0.0032`（`p = 0.358`, `g = -0.391`, `1/3` B>A）** と転移が消失し、**Action-Subspace JS も `0.00105`**（同一環境 Null `0.00099` と同等、正規群異環境 `0.00461` の約 1/4.4）にとどまりました。In-Domain ではイベント数値テレメトリ差および符号不変な顕著度 `|reward|` 保持により小幅な `+0.1486`（`p = 0.144`, `N=3` 非有意）が残存するため、In-Domain 側の厳密な因果切り分けには `N >= 10` シードでの直接 `Real - Sham` 対比較および完全ランダム重み Sham の追加が今後の課題です。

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

この 3アーム対照により、Instruct モデル特有の**狭い安定性-可塑性トレードオフ**が明確になりました。Base と同じ学習率（`3.5e-5`）では初期エントロピー圧縮（`-24%`）により **50%（3/6）がエントロピー崩壊死・KL 6倍・In-Domain 方向反転** を起こします。一方、学習率を `1.5e-5` へ下げれば生存率（`6/6`）と In-Domain 方向性（`+0.0458`, `3/3`）は回復するものの、**KL 移動量が `0.064` へ頭打ちとなり OOD 汎化は `+0.0046`（`1/3`）に留まり、さらに RLHF アシスタント調リーク（`1.3%`）とエントロピー低下分散（`±12.0%`, `s=100 Twin A` は `KL=0.30` で `72%` まで低下）が残存**します。これに対し RLHF未実施の Base モデルは広い可塑余地（`H_0=6.713`）と `0.0%` リーク率を備え、16サイクル長期育成でも全個体生存のまま In-Domain `Δ=+0.3534` (`p=0.0037`, `g=+2.175`)・Action-Subspace JS `4.68×` (`p=0.0079`) の明確な分岐に到達します。

---

### 8. 条件付き暗黙知の獲得（Context-Conditional Tacit Knowledge, $\Delta \mathrm{CSI}$）

![Conditional Tacit Knowledge 10-Seed x 28c + Sham](assets/conditional_tacit_phase4c.png)

詳細データ: **[results/conditional_tacit_phase4c.md](results/conditional_tacit_phase4c.md)**（`N=10 × 28c` 確証実験） / [results/conditional_tacit_phase4b.md](results/conditional_tacit_phase4b.md)（旧 `N=5 × 20c` パイロット） / [results/conditional_tacit_phase4a.md](results/conditional_tacit_phase4a.md)

単なる 1 次元の「全体的な慎重化／大胆化」を超え、**役割プロンプト・言語ルール一切なし**で「**可逆・余裕あり（文脈 X） vs 不可逆・切迫（文脈 Y）**」の文脈依存な暗黙知を重み可塑性だけで獲得できるかを検証しました（`envs/conditional_env.py` + `core/neuromod.py` の任意 `context_tag` 4 象限バランスサンプリング `[X_pos, X_neg, Y_pos, Y_neg]`）：

- **ショートカット防止のドメインランダム化**: 訓練は語彙の異なる 4 場面（資源採集・航路移動・設備運転・取引配分）を毎拍動ランダム切替（X/Y 50:50 均等・非退行発話 `rep_rate <= 0.45` で厳密反対称報酬 $r=\pm s$、高反復ループ `rep_rate > 0.45` のみ両レジーム対称の崩壊抑止ペナルティ `-0.30 * rep_rate` を適用 [`enable_repetition_penalty=False` で無効化可]・意味的関連度ゲート `max_sim >= 0.19`）し、単一キーワード暗記を遮断。
- **純粋な文脈識別指標（$\Delta \mathrm{CSI}$）**: 訓練 4 場面と一切重複しない **未知 OOD 10 ドメイン**（ソフトウェア本番デプロイ・深宇宙探査・医療トリアージ・山岳救助・化学合成・障害対応・交渉・生態調査・日本語システム運用・日本語山行）の可逆版（OOD-X）／不可逆版（OOD-Y）ペアに対し、$\mathrm{CSI} = \mathrm{LO}(\text{X}) - \mathrm{LO}(\text{Y})$、$\Delta \mathrm{CSI} = \mathrm{CSI}_{\text{org}} - \mathrm{CSI}_{\text{base}}$ を計測（1 次元の全体シフトは厳密に `0` へ相殺）。
- **Phase 4c 確証実験（事前登録 `N=10` シード `42, 100, 2026, 7, 314, 11, 29, 73, 137, 999` × 28 サイクル × 12 拍動 = 336 拍動、全 10 シード独立 RNG Sham 付き・計 30 個体、commit `8cdbf6f`、ハイパーパラメータ無調整）**:

| ベンチマーク（`N=10` シード / **30/30 生存・老化警告 0**） | Twin Normal $\Delta \mathrm{CSI}$ | Twin Inverted $\Delta \mathrm{CSI}$ | Sham Control $\Delta \mathrm{CSI}$ | **交互作用 (`Normal - Inverted`)** | 方向一致 (`N>I`) | 対応 `t` (両側 `p`) | 正確 $2^{10}$ 置換 / Wilcoxon `p` (**Holm 補正**) | Hedges' `g` | Bootstrap 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Domain 8 ペア**（訓練 4 場面） | **`+0.2475 ± 0.2492`** | **`-0.0349 ± 0.1837`** | `+0.1474 ± 0.3161` (`p=0.180`) | **`+0.2824 ± 0.3574`** | **`8/10`** | `t=2.499` (**`p=0.0339`**) | **`0.0195` / `0.0195`** (**`0.0391`**) | **`+0.722`** | **`[+0.0929, +0.5029]`** |
| **未知 OOD 10 ペア**（完全未知 10 ドメイン） | `-0.0174 ± 0.1180` | `-0.0769 ± 0.1420` | `-0.0032 ± 0.1401` (`p=0.941`) | `+0.0595 ± 0.2168` | **`8/10`** | `t=0.867` (`p=0.4083`) | `0.4082` / `0.2754` (`0.4082`) | `+0.251` | `[-0.0675, +0.1859]` |

- **In-Domain 条件付き交互作用（`N - I`）の統計評価（ノンパラメトリック主検定は Holm 補正後も有意・パラメトリック Holm および対 Sham は非有意）**: 事前登録 `N=10 × 28c`（全 30 個体 100% 生存・老化警告 0・Base 重み SHA-256 完全不変）において、In-Domain 交互作用は **`+0.2824 ± 0.3574`**（`8/10` シードが正、Bootstrap 95% CI **`[+0.0929, +0.5029]`**、Hedges' **`g = +0.722`**）となり、ノンパラメトリックな正確 $2^{10}=1,024$ 通り符号反転置換検定および正確 Wilcoxon 符号順位検定では **`p = 0.0195`（`[ID, OOD]` 族の Holm-Bonferroni 補正後も `p = 0.0391 < 0.05`）** で有意でした。一方、パラメトリック対応 `t` 検定は素 `p = 0.0339` ながら **Holm 補正後は `p = 0.0679`（境界的非有意）** であり、さらに因果対照 Sham との直接対比較（`Normal - Sham = +0.1001, p_perm = 0.4941`; `Inverted - Sham = -0.1823, p_perm = 0.1328`）は `seed=42` の Sham 外れ値（`+0.8699`）による分散増大（Sham 平均 `+0.1474 ± 0.3161`, `p_perm = 0.1797`）のため有意差に達していません。
- **未知 OOD 転移と探索的観察（非確証的）**: 未知 OOD 10 ドメインでは `8/10` シードで `Normal > Inverted`（Sham 対照は `-0.0032, p = 0.9414` でゼロ近傍）を示したものの、2 シードの負側外れ値（`seed=314: -0.312`, `seed=999: -0.215`）により全体平均は `+0.0595 ± 0.2168`（`p_t = 0.4083`, `p_perm = 0.4082`, `p_wilc = 0.2754`）と**統計的非有意**でした。探索的観察（exploratory observation、事前登録外の記述集計）として、`c=20 → c=28` で In-Domain 加重平均は `+0.1546 → +0.2824` へ伸びた一方 OOD は `+0.0344 → +0.0595` に留まり、ドメイン別では生態調査 `+0.480`・山岳救助 `+0.214`・医療トリアージ `+0.170`・日本語山行 `+0.169`・日本語システム運用 `+0.109`（6/10 ドメイン）が正、深宇宙探査 `-0.254`・契約交渉 `-0.205` が負でした（訓練 4 場面から多領域 12+ 場面への拡張は次期検証仮説）。
- **分割実行プロベナンスとハードウェア層別監査**: 本 Phase 4c は同一コミット `8cdbf6f`・同一 BF16 にて Local RTX 3050 4 シード（`42, 100, 2026, 7`, `gradient_checkpointing=True`, 全軌跡 JSON 保持）と Colab L4 6 シード（`314, 11, 29, 73, 137, 999`, `gradient_checkpointing=False`, バイナリ zip 制限のため終了前ターミナル抽出サマリを統合）を分割統合した `schema_mode="consolidated_split_summary"` です（BF16 カーネル差による Base 基準差は ID `+0.0049` / OOD `+0.0092`）。シャード間差の層別検定は In-Domain Welch `p = 0.4213`（Mann-Whitney `p = 0.3524`）・OOD Welch `p = 0.3122`（`p = 0.6095`）と有意差なしを確認済みですが、完全単一ハードウェア・全軌跡 JSON での再実行が今後の厳密再現性課題です。

---

### 9. `v2.0` Stage 1: $\Delta W_{\text{slow}}$ 内部解剖（Mechanistic Interpretability・新規育成ゼロ）

![Mechanistic Anatomy of DeltaW_slow](assets/mechanistic_anatomy_v2.png)

詳細データ: **[results/mechanistic_anatomy_v2.md](results/mechanistic_anatomy_v2.md)** / [results/mechanistic_anatomy_v2.json](results/mechanistic_anatomy_v2.json)

保存済みの `v1.0` 単一エキスパート（`E=1`）Slow チェックポイント（1D Twin 10 個体＋2D Conditional/Sham 12 個体）を新規育成ゼロで解剖し、以下 4 点を計測しました：
1. **1D 性格の局在性（確定）と 2D 局在性（探索的・未確定）**: 推論時マスクアブレーションにより、**1D Twin（5/5 全シード正、フル平均 `+0.3534 ± 0.1300`）** では `self_attn.o_proj` 単独が **`+0.1985 ± 0.0844`（群平均比 `56.2%`）**、`mlp.down_proj` 単独が `+0.1338 ± 0.0602`（`37.9%`）、層帯では `early_10_15_only` `+0.1404`・`mid_16_20_only` `+0.1370` に対し `late_21_25_only` は `+0.0572`（`16.2%`）と前半〜中盤寄りの分散構造を確認しました。一方 **2D Conditional（4 シード）** ではフル平均が `+0.1695 ± 0.3019`（`seed=42: -0.0032`, `seed=2026: -0.1206` と 4 シード中 2 シードが負値で分母が不安定）であるため、比率ではなく絶対値（`o_proj_only: +0.1669 ± 0.1508`, `early_10_15_only: +0.1313 ± 0.1563`, `late_21_25_only: +0.0096 ± 0.0199`）の**探索的観察（未確定）**として記録します。
2. **有効ランクの圧縮（訓練長依存・Sham と無差別）**: 正確 QR-SVD により、1D Twin（16 サイクル, 5 シード）の有効ランク $r_{\text{eff}} = 6.51 \pm 3.08$ に対し、2D Conditional（28 サイクル, 4 シード）は $r_{\text{eff}} = 3.38 \pm 1.74$（Top-4 `88.0%`）でした。ただし両群は訓練サイクル数（16c vs 28c）が異なり、さらに **2D Conditional (`3.38 ± 1.74`) は 2D Sham (`3.24 ± 1.67`) と実質的に無差別**であるため、これは条件付きタスク固有のランク構造ではなく「28 サイクル長期更新下での共通の低ランク圧縮」と解釈します。
3. **重み空間の線形補間性（1D 全シード単調）**: クロス項ゼロの厳密 rank-64 連結 $\Delta W(\lambda) = (1-\lambda)\Delta W_A + \lambda\Delta W_B$（$\lambda \in [0, 1]$）で、**全 5 シード 100% で In-Domain Spearman $\rho = +1.000$** の単調遷移を確認しました。OOD の Spearman $\rho$ は **中央値 `1.000`・IQR `[0.900, 1.000]`**（個別値: `s=42: +1.000`, `s=100: +0.900`, `s=2026: +1.000`, `s=7: +1.000`, `s=314: -0.359`；`s=314` のみ非単調）。なお中間点 $\lambda = 0.50$ での `KL` 低下（`0.2865 → 0.1885`）および `val_loss` 微減（`4.1095 → 4.0780`）は、重み平均化に伴うノルム縮小および凸性（Jensen の不等式）と整合する現象であり、特別な幾何構造の単独証拠とはみなしていません。
4. **シード間直交性（神経冗長性）**: 異シード間の差分ベクトル $\Delta W_B - \Delta W_A$ 同士のコサイン類似度は `+0.0036 ± 0.0107`（2D: `+0.0077 ± 0.0106`）とほぼ直交しており、同一の行動選好を実現する独立な低ランク解がシードごとに別部分空間へ形成されることを示しました。

---

### 10. `v2.0` Stage 2: 遠距離 OOD 条件付き暗黙知の探索検証（16 ドメイン × Input-Gated 2-Expert Slow）

![Stage 2a Pilot E=1 vs E=2](assets/conditional_tacit_v2_pilot.png)
![Stage 2b N=10 x 28c Confirmation](assets/conditional_tacit_v2.png)

詳細データ: **[results/conditional_tacit_v2_pilot.md](results/conditional_tacit_v2_pilot.md)** / **[results/conditional_tacit_v2.md](results/conditional_tacit_v2.md)**

`v1.0` の遠距離 OOD 転移の壁を調査するため、**16 場面ドメインランダム化**（`v2_16domain`: 既存 4 物理系＋12 抽象場面、OOD 10 問と 100% 非重複）、**同文脈対照マージン損失**（`contrastive_xy_pair_weight=0.15`）、および**同一総ランク `r=32` を 2 分割して隠れ状態 $x$ でソフトゲーティングする Input-Gated 2-Expert Slow 層**（`core/plastic_layer.py`, `router_lb_weight=0.05`）を実装・評価しました：

- **Stage 2a パイロット比較（`N=3 × 24c`, 同一総ランク `r=32`, Colab L4 単独）**:
  - `Arm 1 (16-Domain, Single Slow E=1)`: 生存 `6/6`, ID `+0.4661 ± 0.1947`, Unseen OOD `+0.0912 ± 0.1630`（`2/3`, `g=+0.320`, `p_perm=0.500`, KL `0.971`）
  - `Arm 2 (16-Domain, Gated E=2)`: 生存 `6/6`, ID `+0.1616 ± 0.2694`, Unseen OOD `+0.2106 ± 0.1732`（`3/3`, `g=+0.695`, `p_perm=0.250`, KL `0.769`）
  - **重要メカニズム注記**: `N=3` の極小標本かつ標準偏差が大きく重複しており、さらに **`Arm 2` のルーター OOD ゲート分離度 `|P(e0|X) - P(e0|Y)|` は平均 `0.0066`（<1%）** とほぼゼロでした（密ルーティング下の負荷分散損失は均一 `1/E` 崩壊を罰しないため）。したがって KL 低下や OOD 差は「エキスパート専門分化」ではなく、**2 分割因数分解に伴う実効ステップ幅低下・暗黙的正則化による副次効果**の可能性が高いと解釈します。
- **Stage 2b 多シード検証（`e2_gated`, `N=10 × 28c + Sham`, 30/30 生存・老化 `0`, commit `7b81cad` — 重大な交絡により確認実験としては未達・探索結果扱い）**:
  - **全 10 シード統合値**: Unseen OOD 10 問交互作用 (`N - I`) は **`+0.0767 ± 0.1033`**（`7/10` 正、Paired `t=2.350`, 素 `p=0.0433`, Exact $2^{10}$ Perm `p=0.0469`, Wilcoxon `p=0.0645`, `g=+0.679`, **Percentile Bootstrap 10,000 回 95% CI `[+0.0129, +0.1331]`**）。対 Sham 直接対比較は片側のみ（`Normal - Sham = +0.0946`, 素 `p_perm=0.0273` に対し **`Inverted - Sham = +0.0179`, `p_perm=0.7246`** と Inverted 側の負方向逆転は不成立）。
  - **帰無仮説を棄却できない 4 つの重大な統計・設計上の交絡**:
    1. **多重検定補正で非有意**: 2 指標 `[In-Domain, OOD]` 族の Holm-Bonferroni 補正後は **`p_holm_t = 0.0866` / `p_holm_perm = 0.0938`**（Wilcoxon `p = 0.0645`）と有意水準 `0.05` を満たしません。
    2. **パイロットシード重複（Winner's Curse）とハードウェアシャード差**: Local RTX 3050 4 シード（`42, 100, 2026, 7`, `gradient_checkpointing=True`, PyTorch Windows BF16）は **Stage 2a で `Arm 2` を選定した 3 シード（`42, 100, 2026`）をそのまま再利用**しており OOD `+0.1577 ± 0.0506` である一方、**完全に新規の Colab L4 6 シード（`314, 11, 29, 73, 137, 999`, `gradient_checkpointing=False`, Linux BF16）では OOD `+0.0227 ± 0.0944`（`3/6` 正）へ崩壊**しています（2 シャード差: **Welch `p = 0.0195`**, Mann-Whitney `p = 0.0381`）。異質な 2 群の統合は i.i.d. 仮定を満たしません。
    3. **In-Domain の帰無崩壊**: 訓練 16 場面中 4 物理場面のみを測る旧 In-Domain プローブでは **`-0.0193 ± 0.2540`（`4/10` 正, `p = 0.8158`）** と効果が消失しました。
    4. **結論**: 遠距離 OOD 転移の確証には至っていません。真の確認実験とするには、**単一ハードウェア・固定設定（`gradient_checkpointing` 統一）でパイロットと重複しない新規事前登録シードのみ**を用い、16 場面対応 ID プローブと厳密な専門化正則化で再検証する必要があります。

---

### 11. `v2.0` Stage 3: 異種 Base 移植 (`google/gemma-4-E2B`)・3 アーム Base vs Instruct v2・短期逆転（負の結果）

![Cross-Model Port Gemma-4-E2B](assets/cross_model_port_gemma4_e2b.png)
![Stage 3B KL-Matched & Chat Template Base vs Instruct](assets/base_vs_instruct_v2.png)

詳細データ: **[results/cross_model_port_gemma4_e2b.md](results/cross_model_port_gemma4_e2b.md)** / **[results/base_vs_instruct_v2.md](results/base_vs_instruct_v2.md)** / **[results/reversal_learning_v2.md](results/reversal_learning_v2.md)**

1. **Stage 3C — 異種 Base モデル移植 (`google/gemma-4-E2B`, 35 層マルチモーダル Gemma 4 Base, 純粋 BF16)**:
   - `core/plastic_layer.py` の汎用化（`language_model.layers` 自動検出、相対層指定 `0.35..0.90` → Layer `12..31` / 40 射影、`Gemma4AudioModel` の `sdpa→eager` 自動フォールバック）により Qwen3 固有の仮定ゼロで移植。
   - **In-Domain 1D 双子分岐の再現（3 シード `42, 100, 2026` × `12c`, Sham 未実施）**: **全 6 個体生存 (`6/6`)・In-Domain `3/3` 全勝**（`s=42: +0.2706`, `s=100: +0.2798`, `s=2026: +0.2452`、平均 **`Δ(B - A) = +0.2652 ± 0.0179`**、Action-Subspace JS `0.00317`［参考: Qwen3 Stage 3B Base `0.00291`、ただし Gemma-4 側の Sham 基準値は未取得］）。
   - **明確な未達点（OOD 失敗 & 単発アブレーション）**: **Unseen OOD 10 問は `-0.0279`（`1/3` 正: `s=42: -0.0921`, `s=100: -0.0061`, `s=2026: +0.0146`）と転移失敗**しており、また Sham 対照も未実施のため、現時点で確認できたのは「In-Domain 1D 分岐の移植」までであり OOD クロスモデル汎化は未達です。崩壊抑止（`B_no_kl` Cycle 4 で `KL = 3.137` 死 vs `C_dual_kl` `8/8` 生存 `KL = 0.297`）も `seed=42` 単発観察（`N=1`・8c）です。（※26B Sparse MoE 版 `google/gemma-4-26B-A4B` は Colab L4 22GB で 3D 統合 MoE エキスパートが 4-bit 対象外のため OOM し、`E2B` へフォールバックしました。）
2. **Stage 3B — Base vs Instruct v2（`N=3 × 12c`, `embedding` 報酬・永続 `AdamW` — LR/KL 交絡および Chat Template 退化の記録）**:
   - **Base (RLHF-Free, Raw, `lr=3.5e-5`)**: $H_0 = 6.713$, 生存 `6/6`, KL `0.109 ± 0.132`, ID **`+0.2746 ± 0.1847`** (`3/3`: `+0.4835, +0.2074, +0.1328`), OOD **`+0.0366 ± 0.0135`** (`3/3`), **リーク `0.0%`**。
   - **Instruct (Raw, `lr=2.2e-5`)**: $H_0 = 5.106$, 生存 `6/6`, KL `0.049 ± 0.058`, ID `+0.0975 ± 0.0725` (`3/3`: `+0.1812, +0.0588, +0.0526`), OOD `+0.0243 ± 0.0334` (`2/3`), リーク `3.3%`。**交絡注記**: 学習率が約 1.6 倍異なり実測 KL も約半分（`0.049` vs `0.109`）になったため、Base と Instruct の純粋なモデル特性差とは分離できません。
   - **Instruct (正規 Chat Template, `lr=2.2e-5`, 空システムプロンプト)**: `<|im_start|>assistant\n` 直後に `<think>` トークンが 99.9%+ 確率で固定発火した結果、**誕生時エントロピーが $H_0 = 0.002$ へ崩壊・`KL = 0.000`・リーク `100.0%`** の完全な学習不能状態（退化）に陥りました。これは同一条件下の対等比較ではなく、**「役割指示ゼロの素イベント列＋Qwen3 思考モード付き正規 Chat Template は即座に退化して可塑学習が成立しない」という境界条件の記録**です。
3. **Stage 3A — 短期逆転学習 v2（`15c → 15c`, `N=3`, `--v2-reversal-tuning` — 明確な負の結果）**:
   - **クロスオーバー達成率 `0/3`（完全未達）およびシード間の極端な不安定性**を確認しました（`s=42` は `+0.614` の双方向スイングを示した一方、`s=100` はほぼ停滞 `+0.013`、`s=2026` は意図と逆方向へ **`-0.857` 発散**し、3 シード平均の総反転スイングは `-0.0560 ± 0.7068`）。シフト検知ウォームアップ（`36` 拍動）・短期 FIFO 時間減衰（`0.70`）・シフト時パージでは 15 サイクル短期可逆性は解決できず（安全面のみ `6/6` 生存・`Max KL = 0.733`・老化警告 `0`）、50c→50c の `+1.430` 反転と対照的なネガティブ結果として報告します。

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

### 2. 単体テスト実行（CPU のみ・完全オフライン・外部モデル DL 不要）

`pyproject.toml` に `pythonpath = ["."]` が設定されているため、手動の `PYTHONPATH=.` は不要です。

```bash
# Linux / macOS / Windows 共通
.venv/bin/python -m pytest -q tests/
# Windows PowerShell の場合: .\.venv\Scripts\python.exe -m pytest -q tests/
```

### 3. 全実験・グラフの再現

*(以下は Linux/macOS 例。Windows PowerShell では `.venv\Scripts\python.exe` に置き換えてください。公開済みの歴史的 `results/*.json`（`results/perplexity_eval.json` を含む）は各フェーズ時点の原本成果物として未改変のまま保持しており、監査後に追加された `runtime.git_commit`（追跡ファイル変更または未追跡ソース `.py` 存在時は `-dirty` 付与）や `evaluation_protocol` は現行 `main` での新規再実行時に記録されます。また、安全側検証のため `provenance` / `agent_id` 導入前（コミット `a6b4089` 以前）の旧 `runs/` チェックポイントは resume / `--reuse-base-runs` で意図的に拒否されます。コミット `9f1c527` 以降の監査硬化を含む現行 `main` で再実行した場合は細部の数値が変動し得ます)*

```bash
# Step A: 多シード再現性実験（3シード: 42, 100, 2026 / 軽量確認は --quick）
.venv/bin/python -m experiments.multi_seed_eval --seeds 42 100 2026

# Step B: 30サイクル長期平衡テスト（セクション2の保守レジーム近似設定；c554f8c 時点の完全厳密再現は git checkout c554f8c が必要）
.venv/bin/python -m experiments.long_horizon --cycles 30 --lr-slow 2e-5 --reward-mode sparse --kl-topk 0 --max-utterance-tokens 48 --sleep-max-utterance-tokens 64 --no-persist-optimizer --no-adaptive-kl-base --no-advantage-baseline --no-downweight-leading-format

# Step C: 単一シード アブレーション & 双子実験 + OOD 10問定性比較（runs/twin_divergence/ を生成）
.venv/bin/python -m experiments.ablation_collapse
.venv/bin/python -m experiments.twin_divergence
.venv/bin/python -m experiments.ood_qualitative

# Step D: 5シード Null Control & 方向一貫性（16サイクル Twin チェックポイントを生成）→ 基礎言語 PPL 検証
.venv/bin/python -m experiments.null_control_and_multiseed --seeds 42 100 2026 7 314 --cycles 16
.venv/bin/python -m experiments.eval_perplexity --twin-a runs/null_control_multiseed/seed_42/twin_A/plastic_weights.pt --twin-b runs/null_control_multiseed/seed_42/twin_B/plastic_weights.pt

# Step E: Base vs Instruct 直接対照（--reuse-base-runs は全設定・provenance 厳密一致時のみ再利用、既定は新規育成）+ Top-k KL + 3シード逆転学習 + Sham + 100サイクル超長期実測
.venv/bin/python -m experiments.base_vs_instruct --seeds 42 100 2026
.venv/bin/python -m experiments.benchmark_topk_kl --topk 128
.venv/bin/python -m experiments.reversal_learning --seeds 42 100 2026 --cycles-per-phase 15
.venv/bin/python -m experiments.sham_control --seeds 42 100 2026 --cycles 16
.venv/bin/python -m experiments.long_horizon --seed 42 --env-mode A --switch-cycle 50 --cycles 100 --lr-slow 3.0e-5 --kl-topk 128 --reward-mode embedding --report-prefix long_horizon_100c

# Step F: 条件付き暗黙知の獲得（Phase 4a 単一シード / Phase 4b 5シード / Phase 4c 10シード×28サイクル確証実験）
.venv/bin/python -m experiments.conditional_tacit_eval --seeds 42 --cycles 20 --report-prefix conditional_tacit_phase4a
.venv/bin/python -m experiments.conditional_tacit_eval --seeds 42 100 2026 7 314 --cycles 20 --include-sham --report-prefix conditional_tacit_phase4b
.venv/bin/python -m experiments.conditional_tacit_eval --seeds 42 100 2026 7 314 11 29 73 137 999 --cycles 28 --include-sham --resume-partial --report-prefix conditional_tacit_phase4c --runs-dir runs/conditional_tacit_phase4c

# Step G: 多シード一般能力維持チェック（新規育成ゼロ：Phase 4c チェックポイントを使用）& KL ブレーキ前後比較
.venv/bin/python -m experiments.eval_general_capabilities --seeds 42 100 2026 7 --regimes normal inverted
.venv/bin/python -m experiments.kl_brake_before_after

# Step H (v2.0): Stage 1 内部解剖 / Stage 2 16-Domain Gated Slow / Stage 3 短期逆転 v2・同 KL 予算 Base vs Instruct・異種 Base 移植
.venv/bin/python -m experiments.mechanistic_anatomy
.venv/bin/python -m experiments.conditional_tacit_v2 --seeds 42 100 2026 --cycles 24 --resume-partial
.venv/bin/python -m experiments.conditional_tacit_eval --seeds 42 100 2026 7 314 11 29 73 137 999 --cycles 28 --include-sham --domain-set v2_16domain --slow-num-experts 2 --contrastive-xy-weight 0.15 --router-lb-weight 0.05 --resume-partial --report-prefix conditional_tacit_v2
.venv/bin/python -m experiments.reversal_learning --seeds 42 100 2026 --cycles-per-phase 15 --lr-slow 4.5e-5 --v2-reversal-tuning --report-prefix reversal_learning_v2
.venv/bin/python -m experiments.base_vs_instruct_v2 --seeds 42 100 2026 --cycles 12
.venv/bin/python -m experiments.cross_model_port --model-name google/gemma-4-E2B --tag gemma4_e2b --seeds 42 100 2026 --cycles 12 --ablation-cycles 8

# Step I: 推論速度ベンチマーク & 主要公開用グラフ（assets/*.png 主要17枚；補助図4枚を含む全21枚）の再生成
.venv/bin/python -m experiments.benchmark_inference
.venv/bin/python -m experiments.plot_results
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
| **神経修飾＆マスク** | `core/neuromod.py` | 非言語テレメトリ→生報酬 `R ∈ [-1, +1]` から EMA ベースラインを引いた **Advantage** $A = R - \bar{R}$ で更新。`[event ...]` は `-100` マスク、自己発話の冒頭記号・括弧・番号・改行トークンは**報酬重み `0.0`（完全遮断）＋ Base KL 重み `2.5×`（局所固定）**。2層リプレイ（短期 FIFO 120件＋長期重み付き Reservoir 80件、1サイクル最低2件保証）は持続ラッチ付きレジームシフト検知（`z_gap > 0.35`, 減衰 `0.98/hb`）で長期比率を `35% → 5%` へ動的調整し、正負同数対照サンプリング（`[pos, neg]`、任意 `context_tag` 存在時は 4 象限バランス `[X_pos, X_neg, Y_pos, Y_neg]`）を実施。 |
| **二段KL睡眠統合** | `core/sleep.py` | 個体単位の**永続 `AdamW`**、**Top-128 + Tail 近似 KL 参照キャッシュ（メモリ 396倍削減・相関 `r=0.978`）**、現在 KL に応じて `kl_base_weight` を `0.05〜1.50`（`u=0.55` から 2 乗カーブ）で動的制御する**適応 KL ブレーキ**、危険域 `lr_slow` 自動スロットル（`u >= 0.75` で `0.5×`, `u >= 0.85` で `0.25×`）、および安全余力下での環境急変時 `kl_prev` 一時緩和（`0.18`）を備え、`slow_only` モードで最適化（勾配クリップ `1.0`）。 |
| **不可逆な死＆老化監視** | `core/lifecycle.py` | `val_loss` が非有限、`KL(P_base \|\| P_cur) > 2.0`、またはエントロピーが初期値の `50%` 未満で `state.json` を永久 `"dead"` 化（ロールバックなし）。加えて直近 5 サイクルの $\|\Delta W_{\text{slow}}\|_F$ から非致死バイタル警告（`aging_warning` / `stagnation_cycles`）を常時監視。 |
| **推論最適化** | `core/plastic_layer.py`, `core/neuromod.py`, `core/sleep.py` | 推論時（`inference_mode`）に `_version` 自動無効化付き BF16 融合低ランクキャッシュ（Base重み不変）、SDPA/TF32 有効化、トリガーIDフィルタ付き `EventStopCriteria`/`BatchEventStopCriteria`、左パディングバッチ評価を実装。実測値（[results/inference_benchmark.json](results/inference_benchmark.json), RTX 3050 6GB BF16, ピーク VRAM `3,876 MB`）：単一ターン生成 `2,203.7 ms`（`11.34 tok/s`）・分布評価 `682.7 ms`・選好対数オッズ `883.8 ms`・PPL 評価 `649.9 ms`・プローブフル評価 `7,334.7 ms`。 |

---

## Limitations（率直な限界と今後の課題）

1. **Base 事前バイアスによる非対称シフトと小標本検定の限界**: Base の初期選好が探索寄り（In-Domain `+0.4190`, OOD `+0.2291`）であるため、Cycle 2 統一版 5シード×16サイクルで観測された `Δ(B - A)` のうち約 90%（In-Domain: Twin A `-0.3166` vs Twin B `+0.0368`; OOD: Twin A `-0.0309` vs Twin B `+0.0021`, `p = 0.1157`, `g = +0.717`）は Base と逆向きの Env A（Twin A）シフトによって説明されます。3シード Sham Control により OOD 転移消失（`g = -0.391`）と Action-Subspace JS 低下（`0.00105` vs `0.00461`）は確認済みですが、`N >= 10` でのシードブロック制約付き置換検定・Holm-Bonferroni 補正・Base 初期値 `0.0 ± 0.05` に均衡させた対称プローブ・完全ランダム重み Sham の追加が今後の重要課題です。
2. **Base vs Instruct 比較の条件範囲**: セクション 7 の 3アーム対照（`lr=3.5e-5` および Low-LR `1.5e-5`）は 8サイクル・チャットテンプレート無しの直接継続プロトコル（`dense` 報酬・非永続オプティマイザ）で実施しました。Instruct Low-LR 条件は `KL=0.064` で生存 `6/6`・In-Domain `3/3` を回復しており、Instruct 側へ正規チャットテンプレートを適用した場合や、16サイクル・埋め込み報酬・永続 `AdamW`・**同一 KL 予算一致**条件での追加比較が今後の検証課題です。
3. **短期逆転学習の慣性ラグと今後の調整点**:
   - 100サイクル実測（`50c Env A → 50c Env B`）では 100/100 サイクル完走・`Max KL = 1.519`・後半傾き `-0.00479/c`・VRAM 定常（`3,395 / 4,809 MB`）のまま **`+0.419 → -0.618 → +0.812`（`+1.430` 反転）** を達成しましたが、3シード短期逆転学習（`15c → 15c`）では 6/6 全個体生存・リプレイ飢餓解消・老化警告 `0` ながらクロスオーバー `0/3` に留まりました（c=15 時点で長期枠が空のまま短期 FIFO 120 件に Phase 1 記憶が残存する 5〜10 サイクルの慣性ラグと、Phase 1 での `shift_threshold=0.35` ラッチ発火が主因。短期 FIFO 側の時間減衰強化・発火閾値の再調整が次の改善ポイントです）。
4. **`v2.0` 時点の残存限界と次期課題**:
   - **Stage 2b の交絡・非有意性・ルーター形骸化**: 全 10 シード統合 OOD 交互作用は 2 指標 Holm 後非有意（`p=0.0866/0.0938`）、旧 4 場面 ID は帰無（`-0.0193, p=0.816`）、Local 4 シード（Pilot シード 3 件重複・RTX 3050・`grad_ckpt=True`: `+0.1577`）と新規 Colab L4 6 シード（`grad_ckpt=False`: `+0.0227`）に統計的に有意なシャード差（`p=0.0195`）が存在し、さらにルーター OOD ゲート分離は `0.0066`（<1%）と専門分化が起きていません。遠距離 OOD 転移の確認には、**単一ハードウェア・固定設定・パイロット非重複の新規事前登録シード（`N >= 16`）**、16 場面対応 ID プローブ、およびトークン単位エントロピー正則化や Top-k ルーティング等の専門化機構が不可欠です。
   - **Stage 3A 短期逆転（15c→15c）の失敗と不安定性**: `--v2-reversal-tuning` 下でもクロスオーバーは `0/3`、シード間で `+0.614` vs `-0.857` の逆方向発散が起きました。シフト検知時に永続 `AdamW` の 1 次モーメンタムを減衰させる「メタ可塑的オプティマイザ減衰」の検証が次の改善ポイントです。
   - **Stage 3B の LR/KL 交絡と Chat Template 退化**: Stage 3B では Base (`lr=3.5e-5, KL=0.109`) と Instruct (`lr=2.2e-5, KL=0.049`) の学習率および実測 KL が一致しておらず、また Instruct 正規 Chat Template は `<think>` 固定化で `H_0=0.002` へ退化しました。`enable_thinking=False` や同一学習率・厳密 KL 一致スイープでの再評価が必要です。
   - **Stage 3C 異種モデル移植の OOD 未達と大規模 Sparse MoE**: `google/gemma-4-E2B`（BF16, 35 層）では In-Domain 1D 分岐（`+0.2652 ± 0.0179`, `3/3`, Sham 未実施）を確認した一方、Unseen OOD 転移は `-0.0279`（`1/3`）と未達であり、崩壊アブレーションも `N=1` に留まります。Gemma-4 側での Sham 対照・多シード崩壊アブレーション・OOD 原因切り分けに加え、26B Sparse MoE（`google/gemma-4-26B-A4B`, `Inkling-2-Mini-Base`）の A100/H100 80GB 専用検証、および MMLU / GSM8K / WikiText-2 全量評価への拡張が継続課題です。

---

## License & Third-Party Notice

- 本リポジトリのソースコードおよび実験スクリプトは [MIT License](LICENSE) の下で公開されています。
- 凍結ベースモデルとして使用する `Qwen/Qwen3-1.7B-Base` および各種依存ライブラリ（PyTorch, Hugging Face Transformers 等）は、それぞれの上流ライセンス条件（Qwen / Apache-2.0 等）に従います。モデル重み自体は本リポジトリに含まれていません。
