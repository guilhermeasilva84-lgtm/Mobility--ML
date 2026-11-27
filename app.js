const main = document.querySelector('#main')
const paths = { previsoes: 'Previsões', avaliacao: 'Avaliação', monitoramento: 'Monitoramento', integracoes: 'Integrações' }
const labels = { band: 'Faixa nominal de 90%', prediction: 'Modelo', actual: 'Observado', baseline: 'Semana anterior' }
const colors = { band: '#bad5f7', prediction: '#265cce', actual: '#097c69', baseline: '#b36739' }
const visible = new Set(Object.keys(labels))
const decimals = new Intl.NumberFormat('pt-BR', { maximumFractionDigits: 1 })
const counts = new Intl.NumberFormat('pt-BR', { maximumFractionDigits: 0 })
const state = { report: null, dates: null, day: null, sample: null }
let drawObserver
let renderToken = 0
let noticeTimer

const textHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (letter) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[letter])
const percentage = (value) => value == null ? '—' : decimals.format(value * 100) + '%'
const dayLabel = (iso) => iso.split('-').reverse().join('/')
const pageName = () => {
  const slug = location.hash.slice(1)
  return Object.hasOwn(paths, slug) ? slug : 'previsoes'
}
const button = (url, title) => '<a class="button" href="' + url + '">' + title + '</a>'

async function request(path, options) {
  const response = await fetch('/api/v1' + path, options)
  if (!response.ok) {
    let detail
    try { detail = (await response.json()).detail } catch { detail = null }
    throw new Error(typeof detail === 'string' ? detail : 'A API retornou HTTP ' + response.status + '.')
  }
  return response.json()
}

function notify(text) {
  const flash = document.querySelector('#notice')
  flash.textContent = text
  flash.hidden = false
  clearTimeout(noticeTimer)
  noticeTimer = setTimeout(() => { flash.hidden = true }, 4200)
}

function header(title, subtitle, actions = '') {
  return '<div class="page-head"><div><h1>' + title + '</h1><p>' + subtitle +
    '</p></div><div class="page-actions">' + actions + '</div></div>'
}

function metrics() {
  const { scores, coverage, relative_wape_improvement, interval_mean_width } = state.report
  const cards = [
    ['WAPE do modelo', percentage(scores.model.wape), 'Referência ' + percentage(scores.baseline.wape), ''],
    ['Erro absoluto médio', decimals.format(scores.model.mae), 'aluguéis por hora', 'amber'],
    ['Redução relativa de WAPE', percentage(relative_wape_improvement), 'no período de teste', 'green'],
    ['Cobertura observada', percentage(coverage), 'Faixa média de ' + counts.format(interval_mean_width) + ' aluguéis', 'purple'],
  ]
  return '<section class="metrics" aria-label="Métricas no teste final">' + cards.map(([label, value, foot, tone]) =>
    '<article class="metric"><div class="metric-top"><span class="metric-shape ' + tone + '" aria-hidden="true"></span>' +
    '<span class="metric-label">' + label + '</span></div><strong>' + value + '</strong><small>' + foot + '</small></article>'
  ).join('') + '</section>'
}

function table(headings, rows) {
  return '<div class="table-scroll"><table><thead><tr>' +
    headings.map((cell) => '<th scope="col">' + cell + '</th>').join('') +
    '</tr></thead><tbody>' + rows.join('') + '</tbody></table></div>'
}

function tr(cells, css = '') {
  return '<tr class="' + css + '">' + cells.map((cell) => '<td>' + cell + '</td>').join('') + '</tr>'
}

function selectDay() {
  return '<label class="day-picker">Data prevista<select id="day-picker">' +
    state.dates.dates.map((date) => '<option value="' + date + '"' + (date === state.day ? ' selected' : '') +
      '>' + dayLabel(date) + '</option>').join('') + '</select></label>'
}

function chart(series) {
  const canvas = document.querySelector('#forecast-chart')
  if (!canvas) return
  const tool = document.querySelector('#chart-tooltip')
  let active = null
  let layout = null

  function plotLine(context, values, hue, dashed, x, y) {
    context.strokeStyle = hue
    context.lineWidth = 2.4
    context.setLineDash(dashed ? [5, 4] : [])
    context.beginPath()
    let draw = false
    values.forEach((value, index) => {
      if (value == null) { draw = false; return }
      if (draw) context.lineTo(x(index), y(value))
      else context.moveTo(x(index), y(value))
      draw = true
    })
    context.stroke()
    context.setLineDash([])
  }

  function paint() {
    const bounds = canvas.getBoundingClientRect()
    const scale = Math.max(1, window.devicePixelRatio || 1)
    const width = bounds.width
    const height = bounds.height
    if (width < 120 || height < 100) return
    canvas.width = Math.round(width * scale)
    canvas.height = Math.round(height * scale)
    const context = canvas.getContext('2d')
    const margin = { left: 43, right: 11, top: 18, bottom: 29 }
    const plotWidth = width - margin.left - margin.right
    const plotHeight = height - margin.top - margin.bottom
    const peak = Math.max(100, ...series.rows.flatMap((point, index) => [
      visible.has('band') ? point.upper : 0,
      visible.has('actual') ? series.actual[index] ?? 0 : 0,
      visible.has('baseline') ? point.baseline : 0, visible.has('prediction') ? point.prediction : 0,
    ]))
    const major = Math.ceil(peak / 200) * 200
    const x = (hour) => margin.left + plotWidth * hour / 23
    const y = (amount) => height - margin.bottom - plotHeight * amount / major
    layout = { x, margin, plotWidth, height }

    context.scale(scale, scale)
    context.strokeStyle = '#e1eaf2'
    context.fillStyle = '#5c7389'
    context.font = '12px system-ui'
    context.textAlign = 'right'
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = major * tick / 4
      context.beginPath()
      context.moveTo(x(0), y(value))
      context.lineTo(x(23), y(value))
      context.stroke()
      context.fillText(counts.format(value), margin.left - 6, y(value) + 4)
    }
    context.textAlign = 'center'
    const ticks = width < 480 ? [0, 6, 12, 18, 23] : [0, 3, 6, 9, 12, 15, 18, 21, 23]
    ticks.forEach((hour) => context.fillText(String(hour).padStart(2, '0') + 'h', x(hour), height - 7))

    if (visible.has('band')) {
      context.fillStyle = '#d8e8fc'
      context.beginPath()
      series.rows.forEach((point, index) => {
        if (index === 0) context.moveTo(x(index), y(point.upper))
        else context.lineTo(x(index), y(point.upper))
      })
      for (let index = 23; index >= 0; index -= 1) context.lineTo(x(index), y(series.rows[index].lower))
      context.closePath()
      context.fill()
    }
    if (visible.has('baseline')) plotLine(context, series.rows.map((row) => row.baseline), colors.baseline, true, x, y)
    if (visible.has('prediction')) plotLine(context, series.rows.map((row) => row.prediction), colors.prediction, false, x, y)
    if (visible.has('actual')) plotLine(context, series.actual, colors.actual, false, x, y)

    if (active !== null) {
      const point = series.rows[active]
      context.strokeStyle = '#386584'
      context.lineWidth = 1
      context.beginPath()
      context.moveTo(x(active), y(0))
      context.lineTo(x(active), y(major))
      context.stroke()
      tool.textContent = String(active).padStart(2, '0') + 'h · Previsto ' + point.prediction +
        ' · Observado ' + (series.actual[active] ?? '—') + ' · Faixa ' + point.lower + '–' + point.upper
      tool.hidden = false
      tool.style.left = Math.max(3, Math.min(x(active) + 5, width - tool.offsetWidth - 2)) + 'px'
    } else {
      tool.hidden = true
    }
  }

  drawObserver = new ResizeObserver(paint)
  drawObserver.observe(canvas)
  canvas.addEventListener('pointermove', (event) => {
    if (!layout) return
    const ft = (event.clientX - canvas.getBoundingClientRect().left - layout.margin.left) / layout.plotWidth
    active = Math.round(Math.max(0, Math.min(1, ft)) * 23)
    paint()
  })
  canvas.addEventListener('pointerleave', () => { active = null; paint() })
  canvas.addEventListener('blur', () => { active = null; paint() })
  canvas.addEventListener('keydown', (event) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return
    event.preventDefault()
    active = Math.max(0, Math.min(23, (active ?? -1) + (event.key === 'ArrowLeft' ? -1 : 1)))
    paint()
  })
  document.querySelectorAll('.legend').forEach((item) => item.addEventListener('click', () => {
    const seriesName = item.dataset.series
    if (visible.has(seriesName)) visible.delete(seriesName)
    else visible.add(seriesName)
    item.setAttribute('aria-pressed', String(visible.has(seriesName)))
    paint()
  }))
  paint()
}

function downloadInput(feed) {
  const data = JSON.stringify({
    date: feed.date, history: feed.history, ...(feed.weather ? { weather: feed.weather } : {}),
  }, null, 2)
  const url = URL.createObjectURL(new Blob([data], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = 'previsao-' + feed.date + '.json'
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}

function forecastMarkup(feed) {
  const chartLegend = Object.entries(labels).map(([key, value]) =>
    '<button class="legend" data-series="' + key + '" style="--series:' + colors[key] + '" aria-pressed="' +
    visible.has(key) + '"><i aria-hidden="true"></i>' + value + '</button>'
  ).join('')
  const observed = feed.rows.filter((row) => feed.actual[row.hour] != null)
  const total = observed.reduce((sum, row) => sum + feed.actual[row.hour], 0)
  const predicted = observed.reduce((sum, row) => sum + row.prediction, 0)
  const values = [
    ['Aluguéis observados', counts.format(total)], ['Previstos nas horas observadas', counts.format(predicted)],
    ['WAPE do dia', percentage(feed.metrics.model.wape)], ['Cobertura do dia', percentage(feed.metrics.coverage)],
  ].map(([label, value]) => '<div class="daily-stat"><span>' + label + '</span><strong>' + value + '</strong></div>').join('')
  return '<div class="chart-layout"><section class="panel"><header class="panel-head"><div><h2>Aluguéis por hora</h2>' +
    '<p class="panel-desc">Emissão às 23h do dia anterior · horário local de Washington, D.C.</p></div></header>' +
    '<div class="legends" aria-label="Séries do gráfico">' + chartLegend + '</div>' +
    '<div class="chart-wrap"><canvas id="forecast-chart" tabindex="0" role="img" aria-label="Gráfico das 24 horas do dia. Use as setas ou consulte a tabela."></canvas>' +
    '<div id="chart-tooltip" class="chart-tooltip" aria-hidden="true" hidden></div></div>' +
    '<details class="chart-data"><summary>Ver valores por hora</summary>' +
    table(['Hora', 'Observado', 'Modelo', 'Faixa prevista', 'Semana anterior'], feed.rows.map((row) => tr([
      String(row.hour).padStart(2, '0') + 'h', feed.actual[row.hour] ?? '—', row.prediction, row.lower + '–' + row.upper, row.baseline,
    ]))) + '</details></section>' +
    '<section class="panel"><div class="panel-head"><h2>Resumo do dia</h2><span class="chip">Teste histórico</span></div>' +
    selectDay() + values + '<p class="day-note">' + observed.length + ' de 24 horas têm observação. Métricas usam essas horas.</p>' +
    '<button id="replay" class="button primary full">Registrar no monitor</button>' +
    '<div class="small-actions"><button id="download-input" class="button">Baixar exemplo JSON</button></div></section></div>'
}

async function forecasts(current) {
  main.innerHTML = header('Previsão de demanda', 'Capital Bikeshare · 24 previsões para o dia seguinte.',
    button('/api/v1/evaluation.csv', 'Baixar teste CSV')) + metrics() +
    '<p class="loading" role="status">Calculando a previsão histórica…</p>'
  if (!state.sample || state.sample.date !== state.day) {
    const result = await request('/backtest/' + state.day)
    if (current !== renderToken) return
    state.sample = result
  }
  const feed = state.sample
  main.querySelector('.loading').outerHTML = forecastMarkup(feed)
  document.querySelector('#day-picker').addEventListener('change', (event) => {
    state.day = event.target.value
    void render()
  })
  document.querySelector('#download-input').addEventListener('click', () => downloadInput(feed))
  document.querySelector('#replay').addEventListener('click', async (event) => {
    const trigger = event.currentTarget
    trigger.disabled = true
    try {
      await request('/replays/' + feed.date, { method: 'POST' })
      notify('Previsão histórica registrada. Consulte a aba Monitoramento.')
    } catch (error) {
      notify(error.message)
    } finally {
      trigger.disabled = false
    }
  })
  chart(feed)
}

function evaluation() {
  const { windows, validation, segments, bootstrap, weekly_tracking, data, worst_day, scores } = state.report
  const periods = { train: 'Treino', validation: 'Validação', calibration: 'Calibração', test: 'Teste final' }
  const interval = bootstrap.relative_wape_improvement_95.map(percentage).join(' a ')
  const dateRows = Object.entries(windows).map(([key, range]) =>
    tr([periods[key], range.map(dayLabel).join(' a '), counts.format(data.labeled_hours_by_window[key])]))
  const evalRows = validation.map((entry) =>
    tr([textHtml(entry.name) + (entry.selected ? ' <span class="chip">Selecionado</span>' : ''),
      percentage(entry.wape), decimals.format(entry.mae)], entry.selected ? 'selected-row' : ''))
  const groups = segments.map((entry) =>
    tr([textHtml(entry.name), percentage(entry.model.wape), percentage(entry.baseline.wape), percentage(entry.coverage)]))
  const weeklyMax = Math.max(...weekly_tracking.map((entry) => entry.wape ?? 0))
  const weeks = weekly_tracking.map(({ from, to, wape }) =>
    '<div class="bar-row"><time datetime="' + from + '" title="Até ' + dayLabel(to) + '">' +
    dayLabel(from).slice(0, 5) + '</time><div class="bar-track"><span style="width:' +
    (100 * (wape ?? 0) / (weeklyMax || 1)).toFixed(2) + '%"></span></div><strong>' + percentage(wape) + '</strong></div>').join('')
  main.innerHTML = header('Avaliação do modelo', 'Separação cronológica e comparação com uma referência semanal.',
    '<button id="worst-case" class="button">Ver dia de maior erro</button>') + metrics() +
    '<div class="list-grid"><section class="panel"><div class="panel-head"><div><h2>Janelas do estudo</h2>' +
    '<p class="panel-desc">Horas com alvo e histórico suficiente.</p></div></div>' +
    table(['Etapa', 'Período', 'Horas'], dateRows) + '</section><section class="panel"><div class="panel-head"><div>' +
    '<h2>Comparação em validação</h2><p class="panel-desc">Seleção pela menor WAPE entre os candidatos HGB.</p></div></div>' +
    table(['Candidato', 'WAPE', 'MAE'], evalRows) + '</section><section class="panel"><div class="panel-head">' +
    '<div><h2>Resultados por segmento</h2><p class="panel-desc">Teste final · viés médio de ' +
    decimals.format(scores.model.bias) + ' aluguéis por hora.</p></div></div>' +
    table(['Segmento', 'Modelo', 'Referência', 'Cobertura'], groups) +
    '<p class="day-note">Redução relativa de WAPE entre ' + interval + ' no intervalo bootstrap P95, em blocos de ' +
    bootstrap.block_days + ' dias.</p></section><section class="panel"><div class="panel-head"><div>' +
    '<h2>Erro por semana</h2><p class="panel-desc">WAPE do modelo no teste cronológico.</p></div></div>' + weeks + '</section></div>'
  document.querySelector('#worst-case').addEventListener('click', () => {
    state.day = worst_day
    location.hash = 'previsoes'
  })
}

async function monitoring(current) {
  main.innerHTML = header('Monitoramento', 'Previsões registradas por versão, com observações recebidas via API ou reexecução histórica.',
    '<button id="refresh-monitor" class="button">Atualizar registros</button>') + '<p class="loading">Buscando registros…</p>'
  document.querySelector('#refresh-monitor').addEventListener('click', () => void render())
  const result = await request('/monitor')
  if (current !== renderToken) return
  const own = (source) => result.groups.filter((item) => item.source === source)
    .reduce((total, item) => ({ forecasts: total.forecasts + item.forecasts, evaluated: total.evaluated + item.evaluated }),
      { forecasts: 0, evaluated: 0 })
  const api = own('api')
  const replay = own('replay')
  const num = (label, value) => '<article class="metric"><span class="metric-label">' + label +
    '</span><strong>' + counts.format(value) + '</strong></article>'
  const cards = num('Reexecuções históricas', replay.forecasts) + num('Previsões pela API', api.forecasts) +
    num('Previsões conferidas pela API', api.evaluated) + num('Aguardando observações', api.forecasts - api.evaluated)
  const rows = result.recent.map((item) => tr([
    dayLabel(item.date), item.source === 'replay' ? 'Teste histórico' : 'API', '<code>' + textHtml(item.version) + '</code>',
    item.metrics ? percentage(item.metrics.model.wape) : 'Pendente',
    item.metrics ? percentage(item.metrics.coverage) : '—',
  ]))
  main.querySelector('.loading').outerHTML = '<section class="metrics" aria-label="Contagem de registros">' +
    cards + '</section><section class="panel"><div class="panel-head"><div><h2>Últimas previsões</h2>' +
    '<p class="panel-desc">Até 20 registros. A métrica só aparece quando há valores realizados.</p></div></div>' +
    (rows.length ? table(['Data prevista', 'Origem', 'Versão', 'WAPE', 'Cobertura'], rows) :
      '<div class="empty"><strong>Sem registros</strong><p>Selecione um dia em Previsões e registre a reexecução.</p></div>') + '</section>'
}

function integrations() {
  const { data } = state.report
  main.innerHTML = header('Integrações', 'Origem das observações, exportação analítica e contrato de inferência.') +
    '<div class="list-grid"><section class="panel cloud-card"><div class="panel-head"><h2>Amazon S3</h2>' +
    '<span class="chip">Coleta verificada</span></div><p>Leitura anônima do GHCN-Daily da NOAA pela API GetObject. ' +
    counts.format(data.weather_days) + ' dias da estação <code>' + textHtml(data.station) + '</code> foram preparados para a ablação de clima.</p>' +
    '<a href="https://registry.opendata.aws/noaa-ghcn/" target="_blank" rel="noopener noreferrer">Registro de dados da AWS</a></section>' +
    '<section class="panel cloud-card"><div class="panel-head"><h2>Google BigQuery</h2><span class="chip">Configuração externa</span></div>' +
    '<p>O conector prepara as previsões e observações do teste para análise no BigQuery. A publicação usa as credenciais e o destino do operador.</p>' +
    '<pre>python -m mobility.cloud --table meu-projeto.ml.previsoes</pre>' +
    '<a href="https://cloud.google.com/bigquery/docs/loading-data" target="_blank" rel="noopener noreferrer">Documentação do BigQuery</a></section>' +
    '<section class="panel cloud-card"><div class="panel-head"><h2>API de previsão</h2></div><p>Envie 168 contagens anteriores ' +
    'e receba 24 previsões, referência sazonal e intervalo por hora. Registre as observações depois para medir erro e cobertura.</p>' +
    '<a href="/docs" target="_blank" rel="noopener noreferrer">Abrir documentação interativa</a></section>' +
    '<section class="panel cloud-card"><div class="panel-head"><h2>UCI Machine Learning Repository</h2></div>' +
    '<p>' + counts.format(data.observed_hours) + ' horas observadas de 2011 a 2012. As ' + counts.format(data.missing_hours) +
    ' lacunas foram preservadas como valores ausentes.</p>' +
    '<a href="https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset" target="_blank" rel="noopener noreferrer">Dataset Bike Sharing</a></section></div>'
}

async function render() {
  if (!state.report) return
  const current = ++renderToken
  const page = pageName()
  drawObserver?.disconnect()
  document.querySelector('#page-label').textContent = paths[page]
  document.querySelectorAll('[data-page]').forEach((link) => {
    if (link.dataset.page === page) link.setAttribute('aria-current', 'page')
    else link.removeAttribute('aria-current')
  })
  main.setAttribute('aria-busy', 'true')
  try {
    if (page === 'previsoes') await forecasts(current)
    if (page === 'avaliacao') evaluation()
    if (page === 'monitoramento') await monitoring(current)
    if (page === 'integracoes') integrations()
  } catch (error) {
    if (current === renderToken) main.innerHTML = '<p class="error" role="alert">' + textHtml(error.message) + '</p>'
  } finally {
    if (current === renderToken) main.setAttribute('aria-busy', 'false')
  }
}

async function start() {
  const status = document.querySelector('#system-status')
  try {
    const [report, dates] = await Promise.all([request('/evaluation'), request('/backtest/dates')])
    state.report = report
    state.dates = dates
    state.day = dates.dates.includes(dates.suggested) ? dates.suggested : dates.dates[0]
    document.querySelector('#version').textContent = report.version
    status.lastChild.textContent = ' Modelo carregado'
    await render()
  } catch (error) {
    status.classList.add('offline')
    status.lastChild.textContent = ' API indisponível'
    main.setAttribute('aria-busy', 'false')
    main.innerHTML = '<p class="error" role="alert">Não foi possível iniciar. ' + textHtml(error.message) + '</p>'
  }
}

window.addEventListener('hashchange', () => { void render() })
void start()
