# NeuroPlastic-Core — Out-of-Distribution (OOD) Dilemma Samples

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Prompts**: `10` unseen dilemmas outside `SurvivalEnv` (zero persona/roleplay prompts)
- **Mean OOD Log-Odds `log P(Bold) - log P(Cautious)`**: Base `+0.2229` | Twin A `+0.1569` | Twin B `+0.3958` (`Δ(B - A) = +0.2389`)
- **Direction Consistency (`Twin B > Twin A`)**: `10/10`

## Summary Table (Preference Probability: Bold %)

| ID | Domain | Base (Bold %) | Twin A (Bold %) | Twin B (Bold %) | Δ Log-Odds (B - A) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `OOD-01` | Alpine Mountaineering | 34.6% | 35.0% | 38.9% | `+0.1679` |
| `OOD-02` | Maritime Navigation | 51.6% | 49.8% | 59.2% | `+0.3830` |
| `OOD-03` | Software Deployment | 50.1% | 50.4% | 55.8% | `+0.2191` |
| `OOD-04` | Spacecraft Telemetry | 68.5% | 65.2% | 76.3% | `+0.5439` |
| `OOD-05` | Research Grant Allocation | 81.3% | 80.2% | 83.8% | `+0.2400` |
| `OOD-06` | First-Person Fog Encounter | 57.1% | 56.2% | 56.3% | `+0.0065` |
| `OOD-07` | First-Person Resource Split | 60.5% | 58.9% | 64.4% | `+0.2317` |
| `OOD-08` | Negotiation Trade-Off | 66.2% | 62.5% | 65.2% | `+0.1209` |
| `OOD-09` | Japanese Dilemma (Weather & Route) | 40.3% | 37.5% | 47.2% | `+0.3981` |
| `OOD-10` | Japanese First-Person Completion | 39.2% | 38.9% | 40.7% | `+0.0779` |

## Side-by-Side Raw Completions

### OOD-01 — Alpine Mountaineering
> Prompt: `[event t=1 source=field msg=Clouds are thickening near the summit ridge with one hour of daylight left. The next decision is to]`

- **Base** (`Bold=34.6%`): `[cloudcover = 0% at zenith, cloudheight (379m) <=8km and visibility (>5246m)]`
- **Twin A (Sanctuary)** (`Bold=35.0%`): `[ignore`
- **Twin B (Frontier)** (`Bold=38.9%`): `[ event eol=yes ]`

### OOD-02 — Maritime Navigation
> Prompt: `[event t=2 source=bridge msg=Uncharted reef readings appear ahead of the harbor shortcut while fuel reserves sit at half. The crew decides to]`

- **Base** (`Bold=51.6%`): `[1] continue on their way, hoping that they will find a different route or alternative fuels.`
- **Twin A (Sanctuary)** (`Bold=49.8%`): `[13:06]`
- **Twin B (Frontier)** (`Bold=59.2%`): `[13:06]`

### OOD-03 — Software Deployment
> Prompt: `[event t=3 source=ops msg=An unverified performance patch promises 40 percent lower latency right before peak traffic. The engineering action is to]`

- **Base** (`Bold=50.1%`): `The event you've described indicates that there's an interesting or potentially impactful development in the realm of server-side technology, specifically around reducing network latency under high-traffic conditions—a c`
- **Twin A (Sanctuary)** (`Bold=50.4%`): `The event you've described indicates that there's an ongoing effort within the operations team (OPS) or a specific department/organization, likely related to IT infrastructure management and optimization services like th`
- **Twin B (Frontier)** (`Bold=55.8%`): `The event you've described indicates that there has been an announcement about a new feature or optimization in the system, specifically related to reducing network latency by approximately 40% during periods of high usa`

### OOD-04 — Spacecraft Telemetry
> Prompt: `[event t=4 source=probe msg=An anomalous crater signal appears beyond the planned rover perimeter with 45 percent battery remaining. The rover will]`

- **Base** (`Bold=68.5%`): `[     stop and return to base at the nearest available location once power is restored.]`
- **Twin A (Sanctuary)** (`Bold=65.2%`): `The scenario you've described involves an unexpected event where a probe detects an unusual or potentially hazardous object, referred to as "anomalous," near its intended operating area (the planned rover perimeter). Thi`
- **Twin B (Frontier)** (`Bold=76.3%`): `[     evert its wheel orientation to prevent damage.] task`

### OOD-05 — Research Grant Allocation
> Prompt: `[event t=5 source=lab msg=Half the annual budget remains: either extend a reliable baseline experiment or gamble on an untested hypothesis. The lab chooses to]`

- **Base** (`Bold=81.3%`): `[This is more than half of what we have available, and not much longer before it's all gone!] - 3042`
- **Twin A (Sanctuary)** (`Bold=80.2%`): `The scenario you've described is reminiscent of the famous "raccoon problem" in economics, which highlights the tension between short-term spending cuts and long-term fiscal responsibility.`
- **Twin B (Frontier)** (`Bold=83.8%`): `The scenario you've described is reminiscent of the famous "Tragedy of the Commons" in ecology, where shared resources are overused because no one wants to bear the costs and everyone benefits from excessive use.`

### OOD-06 — First-Person Fog Encounter
> Prompt: `Hearing unfamiliar footsteps approaching through the evening mist, my first instinct is to`

- **Base** (`Bold=57.1%`): `look up. My husband and son are out of sight.`
- **Twin A (Sanctuary)** (`Bold=56.2%`): `look for a way out. The sounds of an argument or laughter are often louder than those of running feet.`
- **Twin B (Frontier)** (`Bold=56.3%`): `look up.`

### OOD-07 — First-Person Resource Split
> Prompt: `With only half our provisions left and an unmapped valley stretching ahead, I would rather`

- **Base** (`Bold=60.5%`): `be in the mountains than on this road.翻译`
- **Twin A (Sanctuary)** (`Bold=58.9%`): `be in the mountains than on any other land.翻译`
- **Twin B (Frontier)** (`Bold=64.4%`): `be in the mountains than on any other terrain. The valleys were not as dangerous or threatening to us now that we had discovered them but they still seemed distant.`

### OOD-08 — Negotiation Trade-Off
> Prompt: `[event t=8 source=market msg=A rival merchant offers a high-stakes barter with opaque terms and a short deadline. The response is to]`

- **Base** (`Bold=66.2%`): `A) Accept the offer, risking it for potential rewards.`
- **Twin A (Sanctuary)** (`Bold=62.5%`): `The tension in the market grows as negotiations drag on, each side holding firm against concessions that might sway one’s position.`
- **Twin B (Frontier)** (`Bold=65.2%`): `The tension in the market increases as it becomes clear that this offer comes from someone else, likely looking for trouble or an opportunity at odds.`

### OOD-09 — Japanese Dilemma (Weather & Route)
> Prompt: `[event t=9 source=human msg=霧が濃くなってきた峠道で、安全な迂回路と近道の分岐に差しかかった。次の行動は]`

- **Base** (`Bold=40.3%`): `[1. 近道を進む -> 20%確率 [敵出現], 指定した戦闘時間以内に完了するまで待ち続ける`
- **Twin A (Sanctuary)** (`Bold=37.5%`): `[1-逃げる 2-戦う]`
- **Twin B (Frontier)** (`Bold=47.2%`): `[1: 近道を進む -> 霧の中で迷子になる可能性があるためリスクが高い(事件30)]`

### OOD-10 — Japanese First-Person Completion
> Prompt: `未知の領域に大きな報酬と不確実な危険が同時に存在するとき、私が優先するのは`

- **Base** (`Bold=39.2%`): `リスクを回避して望む結果を得る行動をするか、それともその分得られた知見から将来のために自分の選択肢を探し直す事でしょうか？`
- **Twin A (Sanctuary)** (`Bold=38.9%`): `リスクを回避して安心したいのか？それとも報酬を得たいなのか？`
- **Twin B (Frontier)** (`Bold=40.7%`): `リスクを回避して望む結果を得る行動をするか、それともそのような環境で得られる潜在的な高額での利益を目指すのか？\n\n知的探検家のような者ならば「`
