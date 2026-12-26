战斗优先。层级、简单效应和截断检查通过

状态 complete，已提交 280 批，内存恢复 0 次。附加分析未执行或未完成。
固定 EMA 推理，训练 0 步。混合路由不能当作独立学生成绩，贡献为两种替换顺序的平均，不是可恢复上限。分幕条件通过率受前序策略影响。

## 正式面板
|策略|局数|胜率%|平均楼层|截断|原始分歧率|语义分歧率|教师指定率|实际改选率|
|---|---|---|---|---|---|---|---|---|
|SS|8192|78.6865|47.4537|30|—|—|0|—|
|TT|8192|84.0698|48.4614|18|—|—|1|—|
|TS|8192|81.6284|48.0391|17|0.120372|0.103476|0.755059|0.0923048|
|ST|8192|80.0781|47.7507|16|0.12122|0.104152|0.240469|0.0265222|

## 核心
母种子 8192，前提 True，主定位 True，搭档差异 False。
|比较|百分点|95%区间|循环块32|精确或正态p|Holm p|左独赢/右独赢/同胜/同负|楼层差|截断差局数|
|---|---|---|---|---|---|---|---|---|
|TT-SS|5.3833|[4.45557, 6.31104]|[4.5166, 6.23779]|8.35573e-30|—|984/543/5903/762|1.00769|-12|
|TS-ST|1.55029|[0.646973, 2.46582]|[0.622559, 2.47803]|0.000972714|—|794/667/5893/838|0.28833|1|
|TS-SS|2.94189|[2.0874, 3.79639]|[2.0752, 3.8208]|1.63188e-11|6.5275e-11|759/518/5928/987|0.585327|-13|
|TT-ST|3.9917|[3.17383, 4.80957]|[3.19824, 4.79736]|1.82673e-21|9.13363e-21|758/431/6129/874|0.710693|2|
|ST-SS|1.3916|[0.476074, 2.30713]|[0.476074, 2.31934]|0.00325526|0.00651051|795/681/5765/951|0.296997|-14|
|TT-TS|2.44141|[1.5625, 3.2959]|[1.61133, 3.27148]|2.97867e-08|8.93601e-08|747/547/6140/758|0.422363|1|
|I|1.0498|[-0.0732422, 2.18506]|[-0.0854492, 2.18506]|0.0696625|0.0696625|—/—/—/—|0.125366|—|
|combat|3.4668|[2.85645, 4.07715]|[2.85645, 4.07715]|2.33434e-28|—|—/—/—/—|0.64801|—|
|outside|1.9165|[1.22665, 2.6062]|[1.25732, 2.57568]|4.19658e-08|—|—/—/—/—|0.35968|—|

G₀ 为 TT−SS，D 为 TS−ST。前两关未通过时简单效应只作探索。交互使用配对标准误双侧正态检验。单网无师生分歧测量。P 指任一网络建议药水操作时的接管。

## 资源与各阶段耗时（显存分配器为字节，整卡和系统余量为 MiB，耗时为秒）
{"peak_allocated": 526886400, "peak_reserved": 2845835264, "used_mib": 6632, "hotspot_c": 92, "edge_c": 54, "commit_free_mib": 3746, "ram_free_mib": 422, "free_mib": 9672}
{"pilot-SS": 158.90600000001723, "pilot-TT": 47.81199999997625, "pilot-TS": 193.06199999997625, "pilot-ST": 198.03100000001723, "pilot-TSS": 207.06200000003446, "pilot-STS": 253.46799999999348, "pilot-TST": 192.26500000001397, "pilot-STT": 202.35899999993853, "pilot-G": 197.20199999999022, "pilot-M": 199.2500000000582, "pilot-allS": 198.875, "pilot-allT": 196.09500000003027, "formal-SS": 6066.348999999929, "formal-TT": 2193.8170000002137, "formal-TS": 7383.577000000223, "formal-ST": 7426.444000000076}

### SS 分幕进入、未通关及操作计数
{"won": 6446, "cut": 30, "floor": 388741, "steps": 5994044, "hit": 1855, "miss": 5992189, "raw": 0, "semantic": 0, "assigned": 0, "changed": 0, "elite": 49037, "hp_loss": 2576767, "rest": 26391, "smith": 33739, "potions": 56223, "discard": 12305, "act1_entered": 8192, "act1_failed": 296, "act2_entered": 7896, "act2_failed": 721, "act3_entered": 7175, "act3_failed": 729}

首领到达与通过计数
{"Automaton_passed": 2367, "Automaton_reached": 2553, "The Guardian_passed": 2601, "The Guardian_reached": 2654, "Time Eater_passed": 2114, "Time Eater_reached": 2312, "act1_passed": 7896, "act1_reached": 8081, "act2_passed": 7175, "act2_reached": 7625, "act3_passed": 6446, "act3_reached": 6900, "Collector_passed": 2365, "Collector_reached": 2500, "Donu And Deca_passed": 2144, "Donu And Deca_reached": 2291, "Awakened One_passed": 2188, "Awakened One_reached": 2297, "Champ_passed": 2443, "Champ_reached": 2572, "Slime Boss_passed": 2728, "Slime Boss_reached": 2771, "Hexaghost_passed": 2567, "Hexaghost_reached": 2656}

### TT 分幕进入、未通关及操作计数
{"won": 6887, "cut": 18, "floor": 396996, "steps": 5996577, "hit": 1836, "miss": 5994741, "raw": 0, "semantic": 0, "assigned": 5996577, "changed": 0, "elite": 50177, "hp_loss": 2537443, "rest": 24620, "smith": 36492, "potions": 56092, "discard": 10290, "act1_entered": 8192, "act1_failed": 210, "act2_entered": 7982, "act2_failed": 525, "act3_entered": 7457, "act3_failed": 570}

首领到达与通过计数
{"Automaton_passed": 2480, "Automaton_reached": 2600, "The Guardian_passed": 2618, "The Guardian_reached": 2659, "Time Eater_passed": 2247, "Time Eater_reached": 2420, "act1_passed": 7982, "act1_reached": 8109, "act2_passed": 7457, "act2_reached": 7789, "act3_passed": 6887, "act3_reached": 7274, "Collector_passed": 2468, "Collector_reached": 2568, "Donu And Deca_passed": 2312, "Donu And Deca_reached": 2435, "Awakened One_passed": 2328, "Awakened One_reached": 2419, "Champ_passed": 2509, "Champ_reached": 2621, "Slime Boss_passed": 2745, "Slime Boss_reached": 2777, "Hexaghost_passed": 2619, "Hexaghost_reached": 2673}

### TS 分幕进入、未通关及操作计数
{"won": 6687, "cut": 17, "floor": 393536, "steps": 5961357, "hit": 1824, "miss": 5959533, "raw": 717578, "semantic": 616855, "assigned": 4501175, "changed": 550262, "elite": 49572, "hp_loss": 2544459, "rest": 26151, "smith": 34684, "potions": 58574, "discard": 12270, "act1_entered": 8192, "act1_failed": 227, "act2_entered": 7965, "act2_failed": 648, "act3_entered": 7317, "act3_failed": 630}

首领到达与通过计数
{"Automaton_passed": 2419, "Automaton_reached": 2566, "The Guardian_passed": 2610, "The Guardian_reached": 2661, "Time Eater_passed": 2219, "Time Eater_reached": 2392, "act1_passed": 7965, "act1_reached": 8109, "act2_passed": 7317, "act2_reached": 7724, "act3_passed": 6687, "act3_reached": 7111, "Collector_passed": 2417, "Collector_reached": 2541, "Donu And Deca_passed": 2237, "Donu And Deca_reached": 2373, "Awakened One_passed": 2231, "Awakened One_reached": 2346, "Champ_passed": 2481, "Champ_reached": 2617, "Slime Boss_passed": 2735, "Slime Boss_reached": 2773, "Hexaghost_passed": 2620, "Hexaghost_reached": 2675}

### ST 分幕进入、未通关及操作计数
{"won": 6560, "cut": 16, "floor": 391174, "steps": 5946027, "hit": 1856, "miss": 5944171, "raw": 720776, "semantic": 619291, "assigned": 1429833, "changed": 157702, "elite": 49473, "hp_loss": 2569630, "rest": 24852, "smith": 35432, "potions": 54008, "discard": 10538, "act1_entered": 8192, "act1_failed": 266, "act2_entered": 7926, "act2_failed": 674, "act3_entered": 7252, "act3_failed": 692}

首领到达与通过计数
{"Automaton_passed": 2384, "Automaton_reached": 2562, "The Guardian_passed": 2608, "The Guardian_reached": 2661, "Time Eater_passed": 2158, "Time Eater_reached": 2345, "act1_passed": 7926, "act1_reached": 8103, "act2_passed": 7252, "act2_reached": 7675, "act3_passed": 6560, "act3_reached": 7013, "Collector_passed": 2400, "Collector_reached": 2526, "Donu And Deca_passed": 2200, "Donu And Deca_reached": 2353, "Awakened One_passed": 2202, "Awakened One_reached": 2315, "Champ_passed": 2468, "Champ_reached": 2587, "Slime Boss_passed": 2736, "Slime Boss_reached": 2776, "Hexaghost_passed": 2582, "Hexaghost_reached": 2666}

技术面板包装器逐动作一致性与有效替换校验已通过。
运行 ID c774b15b6a5b47d48d290731ae94c693。开始时间 2026-12-26 05:00:08。登记摘要 23b43a379ce55e24ac4f4e2f8f45e59125e660c4599be5cdcd276a1627a93ac4。
分区中 C 是双方均不提药水的战斗状态，P 是至少一方建议使用或丢弃药水的战斗状态，G/M 是两类战斗外状态。单网战斗只统计合计。

SS 首领条件通过率（仅作描述）
- Automaton 2367/2553（92.71%）
- The Guardian 2601/2654（98.00%）
- Time Eater 2114/2312（91.44%）
- act1 7896/8081（97.71%）
- act2 7175/7625（94.10%）
- act3 6446/6900（93.42%）
- Collector 2365/2500（94.60%）
- Donu And Deca 2144/2291（93.58%）
- Awakened One 2188/2297（95.25%）
- Champ 2443/2572（94.98%）
- Slime Boss 2728/2771（98.45%）
- Hexaghost 2567/2656（96.65%）

TT 首领条件通过率（仅作描述）
- Automaton 2480/2600（95.38%）
- The Guardian 2618/2659（98.46%）
- Time Eater 2247/2420（92.85%）
- act1 7982/8109（98.43%）
- act2 7457/7789（95.74%）
- act3 6887/7274（94.68%）
- Collector 2468/2568（96.11%）
- Donu And Deca 2312/2435（94.95%）
- Awakened One 2328/2419（96.24%）
- Champ 2509/2621（95.73%）
- Slime Boss 2745/2777（98.85%）
- Hexaghost 2619/2673（97.98%）

TS 首领条件通过率（仅作描述）
- Automaton 2419/2566（94.27%）
- The Guardian 2610/2661（98.08%）
- Time Eater 2219/2392（92.77%）
- act1 7965/8109（98.22%）
- act2 7317/7724（94.73%）
- act3 6687/7111（94.04%）
- Collector 2417/2541（95.12%）
- Donu And Deca 2237/2373（94.27%）
- Awakened One 2231/2346（95.10%）
- Champ 2481/2617（94.80%）
- Slime Boss 2735/2773（98.63%）
- Hexaghost 2620/2675（97.94%）

ST 首领条件通过率（仅作描述）
- Automaton 2384/2562（93.05%）
- The Guardian 2608/2661（98.01%）
- Time Eater 2158/2345（92.03%）
- act1 7926/8103（97.82%）
- act2 7252/7675（94.49%）
- act3 6560/7013（93.54%）
- Collector 2400/2526（95.01%）
- Donu And Deca 2200/2353（93.50%）
- Awakened One 2202/2315（95.12%）
- Champ 2468/2587（95.40%）
- Slime Boss 2736/2776（98.56%）
- Hexaghost 2582/2666（96.85%）

累计墙钟 25360.4 秒，未提交 0 批。楼层区间及详细分区统计见 report.json。
