"use strict";
const el = id => document.getElementById(id);
const {panels, floors, prompts, terminal, curve} = JSON.parse(el("data").textContent);
const models = Object.keys(panels);
let english = false;
const wording = (zh, en) => english ? en : zh;
const outcome = r => r[3] ? wording("截断","Capped") : r[2] ? wording("通关","Win") : wording("未通关","Loss");
const modelLabel = m => wording(m + " 亿", (Number(m)/10).toFixed(1) + "B");
const values = at => models.map(m => panels[m][level][at]);
let level = "10", selected = 4, different = [];
function selectSeed(at, focus = false) {
  const cells = el("matrix").children;
  cells[selected].tabIndex = -1;
  cells[selected].removeAttribute("aria-current");
  selected = at;
  cells[at].tabIndex = 0;
  cells[at].setAttribute("aria-current", "true");
  if (focus) cells[at].focus();
  el("seed").textContent = "SEED " + (62000000 + at);
  el("details").innerHTML = values(at).map((row, i) =>
    '<tr><td>' + modelLabel(models[i]) + '</td><td class="' + (row[2] ? "win" : "loss") + '">' +
    outcome(row) + '</td><td>' + row[0] + '</td><td>' + row[4] + '</td></tr>').join("");
}
function compare(asc, keepSelection = false) {
  const labels = wording(["都未通关","仅 40 亿","仅 38 亿","都通关"],["Both lost","Only 4.0B","Only 3.8B","Both won"]);
  level = asc;
  different = [];
  document.querySelectorAll("[data-asc]").forEach(b => b.setAttribute("aria-pressed", b.dataset.asc === asc));
  el("stats").innerHTML = models.map(m => {
    const rows = panels[m][level];
    const wins = rows.reduce((n, r) => n + r[2], 0);
    const mean = rows.reduce((n, r) => n + r[0], 0) / rows.length;
    return "<div><span>" + modelLabel(m) + wording("步"," steps") + "</span><b>" +
      (wins / rows.length * 100).toFixed(2) + "%</b><span>" + wins + wording(" 胜"," wins") +
      " <span class='sep'>" + wording("平均 ","Avg. floor ") + mean.toFixed(2) + wording(" 层","") + "</span></span></div>";
  }).join("");
  const counts = [0,0,0,0];
  el("matrix").replaceChildren();
  panels["38"][level].forEach((row, i) => {
    const code = 2 * row[2] + panels["40"][level][i][2];
    counts[code]++;
    if (code === 1 || code === 2) different.push(i);
    const b = document.createElement("button");
    b.className = "c" + code;
    b.tabIndex = -1;
    b.title = (62000000 + i) + " · " + labels[code];
    b.setAttribute("aria-label", b.title);
    b.onclick = () => selectSeed(i);
    b.onkeydown = e => {
      const delta = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-32, ArrowDown:32}[e.key];
      if (!delta) return;
      e.preventDefault();
      selectSeed(Math.min(511, Math.max(0, i + delta)), true);
    };
    el("matrix").append(b);
  });
  el("legend").innerHTML = [3,2,1,0].map(i =>
    '<span><i class="c' + i + '"></i>' + labels[i] + " · " + counts[i] + wording(" 局","") + "</span>").join("");
  const delta = Math.abs(counts[2] - counts[1]);
  el("observation").textContent = wording(
    `方格对比 38 亿和 40 亿步。A${asc} 下，两者的通关数相差 ${delta} 局，有 ${different.length} 个种子胜负不同。`,
    `On A${asc}, the 3.8B and 4.0B policies differ by ${delta} ${delta === 1 ? "win" : "wins"} overall. Their outcomes differ on ${different.length} seeds.`);
  selectSeed(keepSelection ? selected : different[0]);
}
el("next").onclick = () => selectSeed(different.find(i => i > selected) ?? different[0]);
document.querySelectorAll("[data-asc]").forEach(b => b.onclick = () => compare(b.dataset.asc));


const zhRooms = {Neow:"开局", Monster:"普通战斗", MonsterElite:"精英战", MonsterBoss:"首领战",
               TreasureBoss:"首领宝箱", Shop:"商店", Treasure:"宝箱", Event:"事件", Rest:"营火"};
const enRooms = {Neow:"Neow", Monster:"Combat", MonsterElite:"Elite", MonsterBoss:"Boss",
                 TreasureBoss:"Boss chest", Shop:"Shop", Treasure:"Chest", Event:"Event", Rest:"Rest site"};
const itemNames = {
  "准备背包":"Bag of Preparation", "铁斩波":"Iron Wave", "观察弱点":"Spot Weakness", "完美打击":"Perfected Strike",
  "突破极限":"Limit Break", "剑柄打击":"Pommel Strike", "双节棍":"Nunchaku", "金属化":"Metallicize",
  "弹珠袋":"Bag of Marbles", "钢笔尖":"Pen Nib", "双重打击":"Twin Strike", "恶魔形态":"Demon Form",
  "硬撑":"Power Through", "岿然不动":"Impervious", "符文圆顶":"Runic Dome", "战斗专注":"Battle Trance",
  "破灭":"Havoc", "外卡钳":"Calipers", "火焰屏障":"Flame Barrier", "狂怒":"Rage", "鸟居":"Torii",
  "英雄宝典":"Enchiridion", "威吓":"Intimidate", "百年积木":"Centennial Puzzle", "耸肩无视":"Shrug It Off",
  "孙子兵法":"Art of War", "闪电霹雳":"Thunderclap", "御守":"Omamori", "诅咒钥匙":"Cursed Key",
  "打击":"Strike", "防御":"Defend", "微笑面具":"Smiling Mask", "锚":"Anchor", "皇家枕头":"Regal Pillow",
  "灯笼":"Lantern", "飞剑回旋镖":"Sword Boomerang"
};
function listItems(items) {
  if (!english) return items.join("、");
  return items.map(name => {
    const base = name.endsWith("+") ? name.slice(0, -1) : name;
    return (itemNames[base] || base) + name.slice(base.length);
  }).join(", ");
}
const y = hp => 164 - hp * 1.87;
const points = floors.map(f => f.floor * 20 + "," + y(f.hp)).join(" ");
el("hp").innerHTML =
  '<defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#60c4b3" stop-opacity=".34"/>' +
  '<stop offset="1" stop-color="#60c4b3" stop-opacity="0"/></linearGradient></defs>' +
  [20,40,60,80].map(v => '<path d="M0 ' + y(v) + 'h1000" stroke="#29434e"/>').join("") +
  '<polygon points="0,168 ' + points + ' 1000,168" fill="url(#area)"/>' +
  '<polyline points="' + points + '" stroke="#63d1ba" stroke-width="4" stroke-linejoin="round" fill="none"/>' +
  floors.map(f => '<circle cx="' + f.floor * 20 + '" cy="' + y(f.hp) +
    '" r="' + (f.room === "MonsterBoss" ? "6" : "3") + '" fill="' +
    (f.room === "MonsterBoss" ? "#fac36e" : "#99e1cf") + '"/>').join("") +
  '<path id="marker" stroke="#fac36e" stroke-width="2" stroke-dasharray="6 6"/>' +
  '<circle id="dot" r="9" fill="#09151f" stroke="#fac36e" stroke-width="5"/>';
function floorAt(i) {
  const f = floors[i];
  el("floor").value = i;
  el("marker").setAttribute("d","M" + i * 20 + " 0v168");
  el("dot").setAttribute("cx",i * 20);
  el("dot").setAttribute("cy",y(f.hp));
  document.querySelectorAll("[data-floor]").forEach(b => b.setAttribute("aria-pressed", +b.dataset.floor === i));
  const title = document.createElement("b");
  title.textContent = wording(`第 ${i} 层　${zhRooms[f.room]}`, `Floor ${i} · ${enRooms[f.room]}`)
    + `　${f.hp_in} → ${f.hp} HP`;
  const detail = document.createElement("p");
  detail.textContent = wording(`第 ${f.act} 幕　·　出牌 ${f.played} 次　·　牌组 ${f.deck} 张　·　${f.gold} 金币`,
    `Act ${f.act} · ${f.played} cards played · ${f.deck} cards in deck · ${f.gold} gold`);
  const changes = document.createElement("p");
  changes.textContent = [
    f.gained.length && wording("新增或升级 ","Added or upgraded ") + listItems(f.gained),
    f.removed.length && wording("移出或替换 ","Removed or replaced ") + listItems(f.removed),
    f.relics.length && wording("获得遗物 ","Relics gained ") + listItems(f.relics)
  ].filter(Boolean).join("　·　") || (i === 50 ? wording("击败第三幕首领，通关。","Act III boss defeated. Victory!")
    : wording("本层牌组与遗物没有变化。","No changes to the deck or relics on this floor."));
  el("summary").replaceChildren(title,detail,changes);
}
el("hp").onclick = e => {
  const bounds = el("hp").getBoundingClientRect();
  floorAt(Math.min(50, Math.max(0, Math.round((e.clientX - bounds.left) * 50 / bounds.width))));
};
el("floor").oninput = e => floorAt(+e.target.value);
document.querySelectorAll("[data-floor]").forEach(b => b.onclick = () => floorAt(+b.dataset.floor));
const translations = [...document.querySelectorAll("[data-en]")].map(node => [node, node.textContent]);
const links = [...document.querySelectorAll("[data-path]")].map(node => [node, node.href]);
const descriptions = [...document.querySelectorAll("[data-aria]")].map(node => [node, node.getAttribute("aria-label")]);
const meta = document.querySelector('meta[name="description"]');
const originalDescription = meta.content;
const copyButtons = document.querySelectorAll("[data-copy]");
copyButtons.forEach(button => {
  const field = el(button.dataset.copy + "-text");
  const message = button.parentElement.querySelector(".feedback");
  button.onclick = async () => {
    const content = field.value;
    try {
      await navigator.clipboard.writeText(content);
      if (field.value === content) {
        message.textContent = wording("已复制，请粘贴给 AI 助手。", "Copied. Paste into your AI assistant.");
      }
    } catch {
      // Local files and permission-restricted browsers may not have clipboard access.
      if (field.value !== content) return;
      field.closest("details").open = true;
      field.focus();
      field.select();
      message.textContent = wording(
        "无法自动复制。请按 Ctrl+C、⌘C 或长按复制选中文本。",
        "Copy the selected text with Ctrl+C, ⌘C or a long press."
      );
    }
  };
});
const names = () => ["Plus3", wording("4M 教师", "4M teacher"), "R12"];
function terminalStats() {
  el("terminal-scores").innerHTML = names().map((label, i) => {
    let wins = 0, cuts = 0;
    terminal.forEach(row => { wins += row[i+1][0]; cuts += row[i+1][1]; });
    return `<div><small>${label}</small><b>${(100*wins/terminal.length).toFixed(3)}%</b><span>${wins} / 8192 · ${cuts} ${wording("截断", "capped")}</span></div>`;
  }).join("");
}
function showTrial() {
  const index = Number(el("trial-id").value);
  const [seed, ...results] = terminal[index];
  el("trial-cmd").textContent = "python scripts/play.py --steps 5440000000 --download --paired " + (index+1) + " --json";
  el("trial-seed").textContent = `#${index+1} / 8192 · ${seed}`;
  el("trial-result").innerHTML = results.map(([won, cut, floor, steps], i) => {
    const status = cut ? wording("截断","Capped") : won ? wording("通关","Win") : wording("未通关","Loss");
    return `<div><small>${names()[i]}</small><strong class="${won ? "won" : "lost"}">${status}</strong><span>${wording("第 "+floor+" 层 · "+steps+" 步", "Floor "+floor+" · "+steps+" moves")}</span></div>`;
  }).join("");
}
el("trial-id").oninput = showTrial;
el("disagree").onclick = () => {
  const slider = el("trial-id");
  for (let offset=1; offset<=terminal.length; offset++) {
    const next = (Number(slider.value)+offset) % terminal.length;
    if (terminal[next][1][0] !== terminal[next][2][0]) {
      slider.value = next;
      showTrial();
      break;
    }
  }
};
el("trend-id").max = curve.length-1;
el("trend-id").value = curve.length-1;
function showCurve() {
  const idx = +el("trend-id").value;
  const [archive, samples, ...wins] = curve[idx];
  const colors = ["var(--gold)", "var(--mint)", "var(--muted)"];
  const x = r => 54 + 550*(r[1]-curve[0][1])/(curve[curve.length-1][1]-curve[0][1]);
  const y = p => 130 - 12*(p-77);
  const grid = [78,82,86].map(p => `<text x="2" y="${y(p)+5}" fill="var(--muted)">${p}%</text><path d="M54 ${y(p)}h550" stroke="var(--rule)"/>`);
  const traces = colors.map((color, i) => {
    const points = curve.map(r => x(r)+","+y(100*r[2+i]/2048)).join(" ");
    return `<polyline points="${points}" stroke="${color}" stroke-width="2.5" fill="none"/><circle cx="${x(curve[idx])}" cy="${y(100*wins[i]/2048)}" r="4" fill="${color}"/>`;
  });
  el("trend").innerHTML = grid.join("") + `<path d="M${x(curve[idx])} 5v125" stroke="var(--paper)" stroke-dasharray="3 4"/>` + traces.join("");
  el("trend-score").innerHTML = `#${archive} · ${samples.toLocaleString("en-US")} ${wording("步", "samples")}` +
    wins.map((w,i)=>`<span style="color:${colors[i]}">${names()[i]} ${(100*w/2048).toFixed(2)}%</span>`).join("");
}
el("trend-id").oninput = showCurve;

function switchLanguage(lang, remember = false) {
  english = lang === "en";
  document.documentElement.lang = english ? "en" : "zh-CN";
  copyButtons.forEach(button => {
    const key = button.dataset.copy;
    el(key + "-text").value = prompts[lang][key];
    button.parentElement.querySelector(".feedback").textContent = "";
  });
  translations.forEach(([node, zh]) => node.textContent = wording(zh, node.dataset.en));
  descriptions.forEach(([node, zh]) => node.setAttribute("aria-label", wording(zh, node.dataset.aria)));
  links.forEach(([node, zh]) => node.href = wording(zh, "https://github.com/ahzyang/SpireNet-STS1/blob/main/" + node.dataset.path));
  meta.content = wording(originalDescription, "Compare Plus3, its teacher and R12 on 8,192 paired seeds and explore a Steam run by floor.");
  document.querySelectorAll("[data-lang]").forEach(b => b.setAttribute("aria-pressed", b.dataset.lang === lang));
  terminalStats();
  showTrial();
  showCurve();
  compare(level, remember);
  floorAt(+el("floor").value);
  if (remember) {
    try { localStorage.setItem("spirenet-language", lang); } catch {}
    try {
      const url = new URL(location.href);
      url.searchParams.set("lang", lang);
      history.replaceState(null, "", url);
    } catch {} // A local file may not support URL changes.
  }
}
document.querySelectorAll("[data-lang]").forEach(b => b.onclick = () => switchLanguage(b.dataset.lang, true));
let initial = new URLSearchParams(location.search).get("lang");
if (!["en","zh"].includes(initial)) {
  try { initial = localStorage.getItem("spirenet-language"); } catch {}
}
switchLanguage(initial === "en" ? "en" : "zh");
