'use strict';
const $ = (s) => document.querySelector(s),
  all = (s) => Array.from(document.querySelectorAll(s));
const { portfolios: P, modes, reports, events, findings } = JSON.parse($('#dataset').textContent);
const icons = {
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  chart: 'M3 3v18h18M6 15l5-6 4 3 6-8',
  bell: 'M5 10a7 7 0 0 1 14 0v4l2 3H3l2-3zM10 20q2 3 4 0',
  folder: 'M2 6a2 2 0 0 1 2-2h5l3 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2z',
  database: 'M3 6a9 3 0 1 0 18 0a9 3 0 1 0-18 0v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0',
  flag: 'M5 22V3m0 1c5-5 9 5 16 0v11c-7 5-11-5-16 0',
  book: 'M12 6C8 3 6 3 2 4v15q5-2 10 1 5-3 10-1V4q-5-1-10 2v14',
  file: 'M5 2h10l5 5v15H5zM14 2v6h6M9 12h7M9 16h6',
  list: 'M4 5h1m4 0h12M4 12h1m4 0h12M4 19h1m4 0h12',
  print: 'M6 9V3h12v6M6 17H3V9h18v8h-3M6 14h12v7H6zM17 11h1',
  reset: 'M4 11a8 8 0 1 1 2 7M4 5v6h6',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v6h16v-6',
  back: 'M20 12H4l7-7m-7 7 7 7',
  close: 'M6 6l12 12M6 18 18 6',
  right: 'M9 5l7 7-7 7',
  wallet: 'M20 7H5a2 2 0 0 1 0-4h13v4M3 5v14a2 2 0 0 0 2 2h15V7M21 12h-6v4h6z',
  gain: 'M3 17l7-7 4 4 7-9m-7 0h7v7',
  drop: 'M3 6l7 7 4-4 7 9m-7 0h7v-7',
  ratio: 'M3 21h18M6 17v-5m6 5V4m6 13V8',
  shield: 'M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM8 11l3 3 5-6',
};
function icon(id) {
  return '<svg class="ico" aria-hidden="true" viewBox="0 0 24 24"><path d="' + icons[id] + '"/></svg>';
}
all('[data-icon]').forEach((el) => el.insertAdjacentHTML('afterbegin', icon(el.dataset.icon)));
const money = (v) => Math.round(v).toLocaleString('zh-CN'),
  pct = (v) => (v * 100).toFixed(2) + '%',
  wan = (v) => (v / 10000).toFixed(2) + ' 万元';
const signed = (v, format) => (v > 0 ? '+' : v < 0 ? '−' : '') + format(Math.abs(v));
const escapeText = (s) =>
  String(s)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
const green = '#00947e',
  blue = '#778db7',
  text = '#64768b',
  line = '#e7edf2';
const portfolio = $('#portfolio'),
  strategy = $('#strategy'),
  baseline = $('#baseline'),
  universe = $('#universe');
const tagname = { core: '双币与多币', single: '单币 · 上限 50%', scale: '按预算缩放带宽' };
function options(select, values, selected) {
  select.replaceChildren(...values.map(([key, val]) => new Option(val, key)));
  if (values.some(([k]) => k === selected)) select.value = selected;
}
for (const [tag, title] of Object.entries(tagname)) {
  const group = document.createElement('optgroup');
  group.label = title;
  for (const [k, v] of Object.entries(P)) if (v.tag === tag) group.append(new Option(v.name, k));
  portfolio.append(group);
}
let year = 0,
  expanded = false,
  sortKey = 'final',
  dir = -1,
  eventExpanded = false;
const days = Array.from({ length: 1582 }, (_, i) =>
  new Date(Date.UTC(2022, 0, 1 + i)).toISOString().slice(0, 10),
);
const periods = [0, 365, 730, 1096, 1461, 1581];
const chart = echarts.init($('#trend')),
  bars = echarts.init($('#bars'));
const tooltip = {
  trigger: 'axis',
  confine: true,
  backgroundColor: '#152f45',
  borderWidth: 0,
  textStyle: { color: 'white', fontSize: 12 },
};
const axes = {
  axisLine: { show: false },
  axisTick: { show: false },
  axisLabel: { color: text, fontSize: 11 },
  splitLine: { lineStyle: { color: line, type: 'dashed' } },
};
function pair() {
  const selected = P[portfolio.value],
    mode = strategy.value;
  const [base, bm] = baseline.value.split(':');
  return [
    [selected, mode],
    [P[base], bm],
  ].map(([p, m]) => ({
    ...p.runs[m],
    name: p.name + ' · ' + modes[m] + (p.tag === 'scale' ? '（比例带宽）' : ''),
  }));
}
function metric(label, value, n, format, ic, good = 1) {
  let delta = Math.abs(n) < 1e-8 ? 0 : n;
  return (
    '<div class="metric"><div>' +
    label +
    icon(ic) +
    '</div><b>' +
    value +
    '</b><small><strong class="' +
    (delta * good > 0 ? 'pos' : delta ? 'neg' : '') +
    '">' +
    (delta ? signed(delta, format) : '持平') +
    '</strong> 较对照组</small></div>'
  );
}
function curves() {
  const series = pair(),
    i = year - 2022,
    start = year ? periods[i] : 0,
    end = year ? periods[i + 1] : 1581;
  // Each mark after the initial balance is the close of the previous UTC day.
  const labels = days
    .slice(start, end + 1)
    .map((_, idx) => (idx === 0 ? days[start] + ' 期初' : days[start + idx - 1]));
  $('#legend').innerHTML = series
    .map((x, i) => '<span><i style="background:' + [green, blue][i] + '"></i>' + x.name + '</span>')
    .join('');
  const maxLabel = chart.getWidth() < 450 ? 4 : 6;
  const selectedTicks = new Set(
    Array.from({ length: maxLabel }, (_, j) => Math.round((j * (end - start)) / (maxLabel - 1))),
  );
  chart.setOption(
    {
      animation: false,
      grid: { left: 43, right: 27, top: 16, bottom: 32 },
      tooltip: {
        ...tooltip,
        formatter: (items) =>
          items[0].axisValue +
          ' UTC<br>' +
          items.map((x) => x.marker + x.seriesName + '　' + money(x.value * 10000) + ' 元').join('<br>'),
      },
      xAxis: {
        ...axes,
        type: 'category',
        data: labels,
        boundaryGap: false,
        splitLine: { show: false },
        axisLabel: {
          ...axes.axisLabel,
          interval: (j) => selectedTicks.has(j),
          formatter: (d) => (year ? d.slice(5) : d.slice(0, 7)),
          hideOverlap: true,
        },
      },
      yAxis: {
        ...axes,
        type: 'value',
        scale: true,
        splitNumber: 5,
        axisLabel: { ...axes.axisLabel, formatter: '{value}万' },
      },
      series: series.map((s, j) => ({
        name: s.name,
        type: 'line',
        showSymbol: false,
        z: 3 - j,
        lineStyle: { width: j ? 1.5 : 2 },
        itemStyle: { color: [green, blue][j] },
        areaStyle: j
          ? undefined
          : {
              color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                { offset: 0, color: 'rgba(0,153,126,.27)' },
                { offset: 1, color: 'rgba(0,153,126,0)' },
              ]),
            },
        data: s.nav.slice(start, end + 1).map((x) => x / 10000),
      })),
    },
    true,
  );
  $('#range').textContent =
    (year ? year + ' 年' + (year === 2026 ? '前四个月' : '') + '收益' : '全期累计收益') +
    '　' +
    series.map((x) => pct(x.nav[end] / x.nav[start] - 1)).join(' / ');
}
function annual() {
  const series = pair();
  bars.setOption(
    {
      animation: false,
      color: [green, blue],
      tooltip: { ...tooltip, valueFormatter: (v) => v.toFixed(2) + '%' },
      legend: {
        top: 8,
        left: 0,
        itemWidth: 10,
        itemHeight: 10,
        textStyle: { fontSize: 11, color: text },
        formatter: (n) => (n === series[0].name ? '所选策略' : '对照组'),
      },
      grid: { top: 52, bottom: 32, left: 46, right: 10 },
      xAxis: {
        ...axes,
        type: 'category',
        data: ['2022', '2023', '2024', '2025', '2026'],
        splitLine: { show: false },
        axisLine: { show: true, onZero: false, lineStyle: { color: line } },
      },
      yAxis: { ...axes, type: 'value', axisLabel: { ...axes.axisLabel, formatter: '{value}%' } },
      series: series.map((s) => ({
        type: 'bar',
        name: s.name,
        barMaxWidth: 28,
        data: periods.slice(1).map((n, i) => (s.nav[n] / s.nav[periods[i]] - 1) * 100),
      })),
    },
    true,
  );
  const rows = [
    ['期末资产', (x) => money(x.final) + ' 元'],
    ['净利润', (x) => signed(x.final - 200000, money) + ' 元'],
    ['复合年化', (x) => pct(x.cagr)],
    ['最大回撤', (x) => pct(-x.dd)],
    ['累计成本', (x) => money(x.fees) + ' 元'],
  ];
  $('#compare').innerHTML =
    '<table class="numeric"><tr><th>全期指标</th><th>所选策略</th><th>对照组</th></tr>' +
    rows
      .map(
        ([n, f]) =>
          '<tr><td>' + n + '</td><td>' + f(series[0]) + '</td><td>' + f(series[1]) + '</td></tr>',
      )
      .join('') +
    '</table>';
}
function update() {
  const selected = P[portfolio.value],
    mode = strategy.value;
  const choices = [
    ['core_G0:B', 'BTC + ETH · 原日线'],
    ['core_G0:D', 'BTC + ETH · 快速＋新闻'],
    ...Object.keys(selected.runs).map((m) => [portfolio.value + ':' + m, '同标的 · ' + modes[m]]),
  ];
  const seen = new Set([portfolio.value + ':' + mode]);
  options(
    baseline,
    choices.filter(([k]) => {
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    }),
    baseline.value,
  );
  const [s, b] = pair();
  const pp = (x) => (x * 100).toFixed(2) + ' 个百分点';
  $('#metrics').innerHTML =
    metric('期末资产', wan(s.final), s.final - b.final, (x) => money(x) + ' 元', 'wallet') +
    metric('复合年化', pct(s.cagr), s.cagr - b.cagr, pp, 'gain') +
    metric('最大回撤', pct(-s.dd), b.dd - s.dd, pp, 'drop', -1) +
    metric('夏普比率', s.sharpe.toFixed(2), s.sharpe - b.sharpe, (x) => x.toFixed(2), 'ratio');
  $('#scope').textContent =
    selected.tag === 'single'
      ? '单币最高使用 50% 资金，其余现金无息。'
      : portfolio.value.endsWith('Dyn')
        ? '每年重选 12 个币，并保留 BTC 和 ETH。'
        : selected.assets.split(' ').length > 2
          ? selected.assets.split(' ').join(' · ') +
            (selected.tag === 'scale' ? '　调仓门槛按资金预算缩放' : '　调仓门槛固定为 5 个百分点')
          : '';
  universe.value = selected.tag;
  curves();
  annual();
  ranking();
}
function changePortfolio(prefer) {
  const runs = P[portfolio.value].runs;
  options(
    strategy,
    Object.keys(runs).map((m) => [m, modes[m]]),
    runs[prefer] ? prefer : 'D',
  );
  update();
}
function reset() {
  portfolio.value = 'core_G0';
  baseline.replaceChildren();
  year = 0;
  expanded = false;
  sortKey = 'final';
  dir = -1;
  all('#period button').forEach((b) => b.classList.toggle('active', b.dataset.year === '0'));
  changePortfolio('D');
}
portfolio.onchange = () => changePortfolio(strategy.value);
strategy.onchange = baseline.onchange = update;
$('#reset').onclick = reset;
$('#period').onclick = (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  year = +b.dataset.year;
  all('#period button').forEach((el) => el.classList.toggle('active', el === b));
  curves();
};
$('#export').onclick = () => {
  const [s, b] = pair(),
    i = year - 2022,
    start = year ? periods[i] : 0,
    end = year ? periods[i + 1] : 1581;
  const csv = [
    'UTC,' + s.name + ',' + b.name,
    ...days.slice(start, end + 1).map((d, j) => [d, s.nav[start + j], b.nav[start + j]].join(',')),
  ].join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8' }));
  a.download = portfolio.value + '_' + strategy.value + '_' + (year || 'full') + '.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
function ranking() {
  const m = strategy.value === 'S' ? 'D' : strategy.value;
  const columns = [
    ['final', '期末资产', wan],
    ['cagr', '年化', pct],
    ['dd', '最大回撤', (x) => pct(-x)],
    ['sharpe', '夏普', (x) => x.toFixed(2)],
    ['fees', '累计成本', (x) => money(x) + ' 元'],
  ];
  const list = Object.entries(P)
    .filter(([, p]) => p.tag === universe.value)
    .sort(
      ([, a], [, b]) => dir * (a.runs[m][sortKey] - b.runs[m][sortKey]) * (sortKey === 'dd' ? -1 : 1),
    );
  $('#ranktitle').textContent = '组合表现 · ' + modes[m];
  $('#ranknote').textContent =
    (strategy.value === 'S' ? '其他标的未回放原日线加新闻，下表显示快速日线加新闻。' : '') +
    '点击列名排序，点击标的查看曲线。跨标的 23 项主要检验校正后均未通过。';
  $('#ranking').innerHTML =
    '<thead><tr><th>投资组合</th>' +
    columns
      .map(
        ([k, label]) =>
          '<th><button data-sort="' +
          k +
          '">' +
          label +
          (sortKey === k ? (dir < 0 ? ' ↓' : ' ↑') : ' ↕') +
          '</button></th>',
      )
      .join('') +
    '</tr></thead><tbody>' +
    list
      .slice(0, expanded ? list.length : 5)
      .map(
        ([k, p]) =>
          '<tr class="' +
          (k === portfolio.value ? 'chosen' : '') +
          '"><td><button data-key="' +
          k +
          '">' +
          p.name +
          '</button></td>' +
          columns.map(([k, , f]) => '<td>' + f(p.runs[m][k]) + '</td>').join('') +
          '</tr>',
      )
      .join('') +
    '</tbody>';
  $('#expand').hidden = list.length <= 5;
  $('#expand').textContent = expanded ? '收起 ↑' : '展开全部 ' + list.length + ' 组 ↓';
}
$('#ranking').onclick = (e) => {
  const { sort, key } = e.target.dataset;
  if (sort) {
    dir = sort === sortKey ? -dir : -1;
    sortKey = sort;
    ranking();
  }
  if (key) {
    portfolio.value = key;
    changePortfolio(strategy.value);
    location.hash = 'overview';
    window.scrollTo(0, 0);
  }
};
$('#expand').onclick = () => {
  expanded = !expanded;
  ranking();
};
universe.onchange = () => {
  expanded = false;
  ranking();
};
function eventTable() {
  const q = $('#search').value.trim().toLowerCase();
  const list = events.filter((r) => r.slice(0, 3).join(' ').toLowerCase().includes(q));
  $('#eventlist').innerHTML =
    list
      .slice(0, eventExpanded ? list.length : 5)
      .map(
        ([t, a, d, w, s, n]) =>
          '<tr><td>' +
          t +
          '</td><td>' +
          escapeText(a) +
          '</td><td>' +
          escapeText(d) +
          '</td><td>' +
          w.toFixed(2) +
          '%</td><td>' +
          (s === null ? '—' : money(s)) +
          '</td><td class="' +
          (n > 0 ? 'pos' : n < 0 ? 'neg' : '') +
          '">' +
          (n === null ? '—' : signed(n, money)) +
          '</td></tr>',
      )
      .join('') || '<tr><td colspan="6">没有匹配事件，请更换关键词。</td></tr>';
  $('#eventmore').hidden = list.length <= 5;
  $('#eventmore').textContent = eventExpanded ? '收起 ↑' : '展开全部 ' + list.length + ' 条 ↓';
}
$('#search').oninput = () => {
  eventExpanded = false;
  eventTable();
};
$('#eventmore').onclick = () => {
  eventExpanded = !eventExpanded;
  eventTable();
};
$('#tabs').onclick = (e) => {
  if (!e.target.dataset.tab) return;
  all('#tabs button').forEach((el) => {
    el.classList.toggle('active', el === e.target);
    $('#' + el.dataset.tab).hidden = el !== e.target;
  });
};
const dialog = $('#reader'),
  paper = $('#paper');
let stack = [],
  current = '';
function openDoc(url, scroll) {
  const [key, anchor] = url.split('#');
  paper.innerHTML = reports[key];
  current = url;
  if (!dialog.open) dialog.showModal();
  $('#back').disabled = !stack.length;
  dialog.scrollTop = scroll ?? 0;
  if (anchor && scroll === undefined) paper.querySelector('#' + CSS.escape(anchor))?.scrollIntoView();
}
document.addEventListener('click', (e) => {
  const a = e.target.closest('a');
  if (!a || e.ctrlKey || e.metaKey) return;
  const href = a.getAttribute('href');
  if (!href) return;
  if (Object.hasOwn(reports, href.split('#')[0])) {
    e.preventDefault();
    if (dialog.open) stack.push([current, dialog.scrollTop]);
    openDoc(href);
  }
});
$('#back').onclick = () => {
  if (stack.length) openDoc(...stack.pop());
};
$('#close').onclick = () => dialog.close();
dialog.onclose = () => {
  stack = [];
  paper.innerHTML = '';
};
dialog.onclick = (e) => {
  if (e.target === dialog) dialog.close();
};
$('#cards').innerHTML = findings
  .map(([title, summary, decision], i) => {
    const tmp = document.createElement('div');
    tmp.innerHTML = title;
    const a = tmp.querySelector('a');
    return (
      '<a class="card" href="' +
      a.getAttribute('href') +
      '"><div class="cardhead">' +
      icon(['wallet', 'chart', 'shield'][i]) +
      a.textContent +
      icon('right') +
      '</div><p>' +
      summary +
      '</p><p>' +
      decision +
      '</p></a>'
    );
  })
  .join('');
function nav() {
  const active =
    all('main section')
      .filter((s) => s.getBoundingClientRect().top <= 120)
      .pop() || $('#overview');
  const atBottom = innerHeight + scrollY >= document.documentElement.scrollHeight - 4;
  all('nav a').forEach((a) =>
    a.classList.toggle('active', a.hash === '#' + (atBottom ? 'plan' : active.id)),
  );
}
window.addEventListener('scroll', nav, { passive: true });
window.addEventListener('resize', () => {
  chart.resize();
  bars.resize();
  curves();
});
$('#print').onclick = () => window.print();
let printState;
window.onbeforeprint = () => {
  printState = [expanded, eventExpanded];
  expanded = true;
  eventExpanded = true;
  ranking();
  eventTable();
  chart.resize();
  bars.resize();
};
window.onafterprint = () => {
  if (printState) [expanded, eventExpanded] = printState;
  ranking();
  eventTable();
  chart.resize();
  bars.resize();
};
const fit = new ResizeObserver(() => {
  chart.resize();
  bars.resize();
});
fit.observe($('#trend'));
fit.observe($('#bars'));
reset();
eventTable();
nav();
