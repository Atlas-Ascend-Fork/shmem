/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
(() => {
  'use strict';
  const model = JSON.parse(document.getElementById('benchmark-report-data').textContent);
  const {records, runs, coverage, summaries, metric_catalog:catalog} = model;
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? '—').replace(/[&<>"']/g,
    c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
  const number = new Intl.NumberFormat('en-US', {maximumFractionDigits:4});
  const fmt = v => typeof v !== 'number' ? v ?? '—' : v && Math.abs(v)<0.0001 ? v.toExponential(3) : number.format(v);
  const unique = values => [...new Set(values.filter(v=>v!=null))];
  const join = values => values.filter(v=>v!=null && v!=='').join(' · ');
  const axisNames = {size_bytes:'消息大小 (B)',cores:'每 PE 核数',qps:'配置 QP 数',pe_count:'参与 PE 数',
    atomic_batch:'Atomic 批量'};
  let binary=false;
  const isTeam = key => ['broadcast','incast','alltoall'].includes(key);
  const teamMetrics = ['collective_epoch_us','collective_payload_gbps'];
  const teamDetails = ['elapsed_ns','useful_remote_bytes','source_payload_bytes','logical_messages','payload_rate_gbps'];
  const selectedMetric = (key=metric) => binary ? key.replace(/_gbps$/,'_gibps') : key;
  const unit = (key=selectedMetric()) => key==='collective_epoch_us'?'µs':catalog[key].unit;
  const metricName = (key=selectedMetric()) => `${catalog[key].label} (${unit(key)})`;
  const statisticsInUnit = point => point.metric_statistics[selectedMetric()];
  // Only presentation uses the input order. Keep original IDs for joins and CSV.
  const runId = r => r.run_id || r.manifest?.run_id || r.source;
  const runIndex = new Map(runs.map(r=>[runId(r),r]));
  const multiple=runs.length>1;
  const runHeader=multiple?['执行编号']:[];
  const labels=new Map(runs.map((r,i)=>[runId(r),multiple?'执行 '+(i+1):'']));
  const runLabel=r=>labels.get(runId(r));
  const runCell=r=>multiple?[`<span title="${esc(runId(r))}">${runLabel(r)}</span>`]:[];
  const detailTitle=r=>`<span title="${esc(runId(r))}">${esc(join([pointLabel(r),runLabel(r)]))}</span>`;
  const sourceRun = row => runIndex.get(row.run_id);
  function ubLabel(config) {
    if (config.engine!=='mte' || config.case==='atomic') return null;
    const bytes=config.resources.ub_bytes_per_owner;
    return '每核 UB '+(bytes%1024===0?fmt(bytes/1024)+' KiB':fmt(bytes)+' B');
  }
  const jobIndex = new Map(runs.filter(r=>r.launch).map(r=>[r.run_id,new Map(r.launch.jobs.map(j=>[j.id,j]))]));
  const caseName = key => ({p2p:'P2P',broadcast:'Team · Broadcast',incast:'Team · Incast',
    alltoall:'Team · AllToAll',atomic:'Atomic'})[key] || key;
  const atomicMode = c => ({lat:'Latency',bw:'Batch'})[c.measurement.atomic_mode];
  const caseLabel = c => join([caseName(c.case),atomicMode(c)]);
  const status = key => ({pass:'通过',passed:'通过',completed:'完成',failed:'失败',running:'执行中',prepared:'已准备',
    not_applicable:'无需校验接收数据',not_run:'未执行',not_requested:'未开启',unknown:'未知',runtime_error:'运行失败',fail_validation:'校验失败',
    timeout:'超时',interrupted:'中断'})[key] || key;
  const failed = row => !['pass','running','not_run'].includes(row.status);
  const pointKey = r => JSON.stringify([r.run_id,r.point_id]);
  const groups = new Map();
  for (const r of records) {
    const key=pointKey(r);
    if (!groups.has(key)) groups.set(key,[]);
    groups.get(key).push(r);
  }
  const table = (headers,rows) => '<table><thead><tr>'+headers.map(v=>`<th>${esc(v)}</th>`).join('')+
    '</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>`<td>${v}</td>`).join('')+'</tr>').join('')+'</tbody></table>';
  function choose(id,values,label,wanted) {
    const select=$(id), previous=wanted ?? select.value;
    select.parentElement.hidden=values.length<2;
    select.innerHTML=values.map((v,i)=>`<option value="${esc(v)}">${esc(label(v,i))}</option>`).join('');
    if (values.includes(previous)) select.value=previous;
    return select.value;
  }
  const hasNonPassing=records.some(r=>r.status!=='pass');
  const trialLabel = r => '第 '+(r.trial_id+1)+' 次测量';
  function pointLabel(row) {
    const c=sourceRun(row)?.plan?.plan.config;
    if (!c) return '—';
    const a=c.case_config;
    const size=a.atomic_batch!=null?'原子批量 '+a.atomic_batch:
      row.size_bytes!=null?fmt(row.size_bytes)+' B':c.case_id;
    return join([caseLabel(c),c.launch.world_size+' PE',size,
      c.engine==='mte'?c.resources.cores+' 核/PE':null,ubLabel(c)]);
  }
  const causeRow = p => groups.get(pointKey(p)).find(r=>r.id===p.task_id);
  const taskLabel = p => p.task_id===sourceRun(p).checks[p.point_id]?.id?'独立正确性校验':trialLabel(causeRow(p));
  function overview() {
    const known=coverage.filter(p=>p.planned!=null), total=known.length;
    const passed=known.filter(p=>p.status==='pass').length;
    const failure=known.find(p=>p.failed || p.check_failures);
    const checks=known.map(p=>sourceRun(p).checks[p.point_id]).filter(Boolean);
    const correct=checks.filter(c=>c.status==='pass').length;
    const counts=(label,n,d,tone)=>`<span>${label}<b class="${d?tone:'warn'}">${d?n+'/'+d:'未知'}</b></span>`;
    $('scope').textContent='全报告 · '+model.coverage_scope;
    $('outcome').innerHTML=counts('全报告通过点',passed,total,failure?'bad':passed===total?'good':'warn')+
      (checks.length?counts('独立校验通过点',correct,checks.length,checks.some(failed)?'bad':correct===checks.length?'good':'warn'):
        '<span>独立正确性校验<b>'+(total?'未开启':'未知')+'</b></span>');
    $('notice').textContent=checks.length && checks.length<total?(total-checks.length)+' 个测试点未开启独立校验':'';
    const first=failure || known.find(p=>p.status==='running') || known.find(p=>p.not_run);
    if (first) {
      const link=document.createElement('a');
      link.href='#detail';
      link.title=first.run_id;
      link.textContent=join([pointLabel(first),runLabel(first),taskLabel(first),status(first.status),first.reason,failure?'查看异常 ↓':'查看进度 ↓']);
      link.onclick=()=>{ $('status-filter').value='open'; filterCoverage(); showCause(first); };
      $('notice').prepend(link);
      $('status-filter').value='open';
    }
    for (const run of runs) {
      const {manifest}=run;
      if (!['failed','interrupted'].includes(manifest?.state)) continue;
      const link=document.createElement('a');
      link.href='#runs';
      link.style.whiteSpace='pre-line';
      link.title=runId(run);
      link.textContent=join([manifest.state==='failed'?'运行失败 (failed)':'运行中断 (interrupted)',
        runLabel(run),manifest.failed_stage,manifest.error||'原因未知','查看运行环境 ↓']);
      link.onclick=()=>{$('runs').open=true;};
      $('notice').append(link);
    }
    $('coverage-csv').textContent=`逐点覆盖 CSV（${coverage.length} 点）`;
    $('status-filter').parentElement.hidden=!records.length;
    $('notes').textContent=model.notes.join(' ');
    $('runs').hidden=!runs.length;
    $('run-hint').textContent=multiple?'执行编号按报告输入顺序排列。悬停在编号上可查看完整 ID。':'悬停在用例名称上可查看完整执行 ID。';
    $('environment').innerHTML=table([...runHeader,'用例','设备','PE 数','CANN','HDK','SHMEM 提交','状态'],runs.map(run=>{
      const plan=run.plan?.plan, software=plan?.environment.software;
      const name=plan?caseLabel(plan.config):run.manifest?.failed_stage;
      return [...runCell(run),`<span title="${esc(runId(run))}">${esc(name)}</span>`,
        ...[plan?.target.soc_type,plan?.config.launch.world_size,plan?.build.cann_version,software?.hdk?.version,
          software?.shmem?.commit?.slice(0,10),status(run.manifest?.state||run.launch?.state)].map(esc)];
    }));
  }
  let points=[], series=[], metric, axis, scope, activeFacet;
  const direction = value => ({bidirectional:'双向',unidirectional:'单向'})[value] || value;
  function describe(s,skip) {
    const c=sourceRun(s).plan.plan.config, a=c.case_config, d=s.dimensions;
    return join([a.dtype,direction(a.direction),
      a.source_memory && a.destination_memory && a.source_memory+' → '+a.destination_memory,
      skip!=='size_bytes' && d.size_bytes!=null?fmt(d.size_bytes)+' B':null,
      skip!=='cores' && d.cores!=null?d.cores+' 核/PE':null,ubLabel(c),
      skip!=='qps' && d.qps!=null?d.qps+' QP':null,skip!=='pe_count'?d.pe_count+' PE':null,
      skip!=='atomic_batch' && d.atomic_batch!=null?axisNames.atomic_batch+' '+d.atomic_batch:null,
      a.root!=null?'Root PE '+a.root:null,
      ({per_qp:'按每 QP 配置',total:'按总量配置',source_payload:'按源端载荷配置',per_message:'按消息配置',
        per_rank_total:'按每 PE 总量配置'})[s.size_scope] || s.size_scope,
      c.measurement.iterations!=null?'每次 '+c.measurement.iterations+' 轮':null]);
  }
  function refresh() {
    $('detail').hidden=true;
    const selected=choose('case',unique(summaries.map(s=>s.case)),caseName);
    const cases=summaries.filter(s=>s.case===selected);
    const engine=choose('engine',unique(cases.map(s=>s.engine)),v=>v.toUpperCase());
    const data=cases.filter(s=>s.engine===engine);
    const axes=Object.keys(axisNames).filter(k=>data.every(s=>s.dimensions[k]!=null));
    const varying=axes.filter(k=>{
      const first=new Map();
      return data.some(s=>{
        const x=s.dimensions[k], group=s.chart_keys[k];
        if (!first.has(group)) first.set(group,x);
        return first.get(group)!==x;
      });
    });
    const fallback=axes.includes('atomic_batch')?'atomic_batch':axes[0];
    axis=choose('axis',varying.length?varying:[fallback],k=>axisNames[k]);
    const facets=new Map(data.map(s=>[s.chart_keys[axis],s]));
    const facet=choose('facet',[...facets.keys()],(k,i)=>{
      const s=facets.get(k), d=s.dimensions, c=sourceRun(s).plan.plan.config;
      return join(['组 '+(i+1),atomicMode(c),s.operation,
        ...(s.case==='alltoall'?[s.algorithm,s.size_scope]:[]),
        direction(c.case_config.direction),ubLabel(c),
        axis!=='cores' && d.cores!=null?d.cores+' 核':null,axis!=='qps' && d.qps!=null?d.qps+' QP':null,
        axis!=='pe_count'?d.pe_count+' PE':null,axis!=='size_bytes' && d.size_bytes!=null?fmt(d.size_bytes)+' B':null,
        c.case_config.root!=null?'Root PE '+c.case_config.root:null,c.case_config.dtype]);
    });
    // A single engine can have both unidirectional and bidirectional runs.
    const group=data.filter(s=>s.chart_keys[axis]===facet);
    const candidates=isTeam(selected)?teamMetrics:Object.keys(catalog);
    const metrics=candidates.filter(k=>catalog[k]?.unit!=='GiB/s' && group.some(s=>s.metric_statistics[k]?.n));
    const c=sourceRun(group[0]).plan.plan.config;
    const defaultMetric=c.measurement.atomic_mode==='lat'?'operation_completion_us':metrics[0];
    metric=choose('metric',metrics,key=>catalog[key].label,activeFacet===facet?undefined:defaultMetric);
    activeFacet=facet;
    $('bandwidth-unit').hidden=catalog[metric].unit!=='GB/s';
    points=group.filter(s=>statisticsInUnit(s)?.n).sort((a,b)=>a.dimensions[axis]-b.dimensions[axis]);
    // A Team size sweep spans runs. Repeated PE counts stay separate, never pooled.
    const connect=axis==='pe_count' && unique(points.map(p=>p.dimensions.pe_count)).length===points.length;
    const bySeries=new Map();
    for (const p of points) {
      const id=connect?null:runId(p);
      if (!bySeries.has(id)) bySeries.set(id,{label:connect?'PE 数趋势':runLabel(p),points:[],color:`hsl(${217+bySeries.size*137.5} 73% 53%)`});
      bySeries.get(id).points.push(p);
    }
    series=[...bySeries.values()];
    const s=points[0], d=s.dimensions;
    const op=s.operation;
    $('heading').textContent=join([caseLabel(c),engine.toUpperCase(),op==='get'?'Get':op==='put'?'Put':op]);
    const repeats=unique(points.map(p=>sourceRun(p).plan.plan.config.measurement.repetitions));
    scope=join([s.algorithm,c.api_variant,s.completion,s.timing_scope,s.sample_scope,s.sample_unit]);
    const singleRun=series.length===1 && !connect;
    $('conditions').title=singleRun?runId(s):'';
    $('conditions').textContent=join([singleRun?runLabel(s):null,sourceRun(s).plan.plan.target.soc_type,describe(s,axis),s.algorithm!=='direct'?s.algorithm:null,
      repeats.length===1?'计划重复 '+repeats[0]+' 次':null,
      ({engine_complete:'引擎完成',team_synchronized:'集合同步完成'})[s.completion]||s.completion]);
    renderTable();
    updateCorePoints();
    const multi=points.some(p=>p.dimensions[axis]!==d[axis]);
    $('trend').hidden=!multi && series.length===1;
    const alreadyOpen=$('trend').open;
    $('trend').open=multi;
    $('legend').innerHTML=series.length===1?'':series.map(({label,color,points},i)=>
      `<button aria-pressed="true" data-series="${i}" title="${esc(runId(points[0]))}" style="color:${color}">● ${esc(label)}</button>`).join('');
    if (alreadyOpen && multi) draw();
  }
  function renderTable() {
    $('chart-title').textContent=metricName()+' / '+axisNames[axis];
    const separate=points.some(p=>p.requested_size_bytes!=null &&
      (p.requested_size_bytes!==p.size_bytes || p.size_scope!==points[0].size_scope));
    const sizes=separate?['请求 B','大小口径']:[];
    const showSize=axis!=='size_bytes' && points.some(p=>p.size_bytes!=null);
    const sizeLabel=points[0].case==='p2p'?'每方向 B':'实际 B';
    if (showSize) sizes.push(separate?sizeLabel:'消息 B');
    const spread=points.some(p=>statisticsInUnit(p).n>1);
    const showRun=multiple && (series.length>1 || axis==='pe_count');
    const columns=[separate && !showSize?sizeLabel:axisNames[axis],...sizes,...(showRun?['执行编号']:[]),metricName()+' · 中位数','通过次数'];
    if (spread) columns.push('min – max','CV');
    columns.push('详情');
    $('summary-table').innerHTML=table(columns,points.map((p,i)=>{
      const st=statisticsInUnit(p);
      const cells=[esc(fmt(p.dimensions[axis]))];
      if (separate) cells.push(esc(fmt(p.requested_size_bytes)),esc(p.size_scope));
      if (showSize) cells.push(esc(fmt(p.size_bytes)));
      if (showRun) cells.push(...runCell(p));
      cells.push(`<b>${esc(fmt(st.median))}</b>`,st.n);
      if (spread) cells.push(st.n>1?esc(fmt(st.min)+' – '+fmt(st.max)):'—',st.cv_pct==null?'—':esc(fmt(st.cv_pct))+'%');
      return [...cells,`<button data-point="${i}">测量明细</button>`];
    }));
    $('note').textContent=join([catalog[metric].description,
      axis==='pe_count'?(series.length>1?'同一 PE 数有多次独立执行，分开展示':'每个点为该 PE 数下通过测量的中位数'):null,
      hasNonPassing?'仅统计通过的测量':null]);
  }
  function coreRows() {
    return points.flatMap(p=>p.core_duration_us.map(c=>({
      run_id:p.run_id,case:p.case,point_id:p.point_id,x:p.dimensions[axis],axis,unit:'µs',
      size_bytes:p.size_bytes,requested_size_bytes:p.requested_size_bytes,size_scope:p.size_scope,
      rounds:sourceRun(p).plan.plan.config.measurement.iterations,...c
    })));
  }
  function updateCorePoints() {
    const select=$('core-point'), previous=select.value;
    const options=points.filter(p=>p.core_duration_us.length).map(p=>{
      const title=join([series.length>1?runLabel(p):null,
        p.size_bytes!=null?(p.case==='p2p'?'每方向 ':'消息大小 ')+fmt(p.size_bytes)+' B':null,
        axis!=='size_bytes'?axisNames[axis]+' '+fmt(p.dimensions[axis]):null,
        p.size_scope==='per_qp'?'每 QP 请求 '+fmt(p.requested_size_bytes)+' B':null]);
      return new Option(title,pointKey(p),false,pointKey(p)===previous);
    });
    select.replaceChildren(...options);
    $('core-times').hidden=!options.length;
    renderCores();
  }
  function renderCores() {
    if ($('core-times').hidden || !$('core-times').open) return;
    const index=points.findIndex(p=>pointKey(p)===$('core-point').value);
    $('core-detail').dataset.point=index;
    const rows=points[index].core_duration_us;
    const max=rows.reduce((m,c)=>Math.max(m,c.median),0);
    const cols=['方向','核编号','耗时中位数 (µs)','最小值 (µs)','最大值 (µs)','通过的测量次数'];
    $('core-table').innerHTML=table(cols,rows.map(c=>[esc(c.direction_id),esc(c.core_id),
      `<div class="core-time"><div><i style="width:${100*c.median/max}%"></i></div><span>${esc(fmt(c.median))}</span></div>`,
      esc(fmt(c.min)),esc(fmt(c.max)),c.n]));
  }
  function statisticsCSV() {
    return points.map(p=>Object.assign({run_id:p.run_id,case:p.case,engine:p.engine,
      operation:p.operation,algorithm:p.algorithm,
      cores:p.dimensions.cores,...(p.dimensions.qps!=null?{qps:p.dimensions.qps}:{}),
      ...(p.case!=='p2p'?{pe_count:p.dimensions.pe_count}:{}),
      ...(p.case==='atomic'?{atomic_batch:p.dimensions.atomic_batch}:{}),
      ...(p.engine==='mte' && p.case!=='atomic'?{ub_bytes_per_owner:sourceRun(p).plan.plan.config.resources.ub_bytes_per_owner}:{}),
      ...(p.requested_size_bytes!=null?{size_bytes:p.size_bytes,requested_size_bytes:p.requested_size_bytes,size_scope:p.size_scope}:{}),
      x:p.dimensions[axis],axis,metric:selectedMetric(),unit:catalog[selectedMetric()].unit,
      completion:p.completion,timing_scope:p.timing_scope,sample_scope:p.sample_scope},statisticsInUnit(p)));
  }

  const shown=i=>$('legend').children[i]?.getAttribute('aria-pressed')!=='false';
  function draw() {
    if (!$('trend').open) return;
    const svg=$('plot'), width=Math.max(360,svg.clientWidth), right=width-28;
    const xs=unique(points.map(p=>Number(p.dimensions[axis])));
    const log=axis==='size_bytes' && xs.every(x=>x>0);
    const scale=x=>log?Math.log2(x):x;
    const min=scale(xs[0]), range=scale(xs.at(-1))-min;
    const x=v=>range?84+(right-84)*(scale(v)-min)/range:(right+84)/2;
    const visible=series.filter((group,i)=>shown(i));
    const yMax=visible.flatMap(group=>group.points).reduce((y,p)=>Math.max(y,statisticsInUnit(p).max),0)*1.1 || 1;
    const y=v=>218-v*174/yMax;
    const text=(xx,yy,label,anchor='middle')=>`<text x="${xx}" y="${yy}" text-anchor="${anchor}" font-size="12">${esc(label)}</text>`;
    const parts=[text(10,18,unit(),'start'),text(width/2,269,axisNames[axis]+(log?' · log₂':''))];
    for (let i=0;i<=4;i++) {
      const v=yMax*i/4;
      parts.push(`<path d="M72 ${y(v)} H${width-10}" stroke="currentColor" opacity=".13"/>`,text(64,y(v)+4,fmt(v),'end'));
    }
    let last=-Infinity;
    for (const v of xs) {
      if (v!==xs.at(-1) && (x(v)-last<86 || right-x(v)<86)) continue;
      last=x(v);
      parts.push(text(last,241,fmt(v),v===xs.at(-1)&&range?'end':'middle'));
    }
    visible.forEach(({color,points})=>{
      const coords=points.map(p=>[x(p.dimensions[axis]),statisticsInUnit(p)]);
      const line=key=>coords.map(([xx,st])=>xx+','+y(st[key]));
      const upper=line('max'), lower=line('min').reverse();
      parts.push(`<g fill="${color}" stroke="${color}"><polygon points="${upper.concat(lower).join(' ')}" opacity=".1"/>`,
        `<polyline points="${line('median').join(' ')}" fill="none" stroke-width="2.5"/>`);
      coords.forEach(([xx,st],i)=>{
        const p=points[i], label=join([pointLabel(p),runLabel(p),fmt(st.median)+' '+unit(),'N='+st.n,runId(p)]);
        parts.push(`<circle cx="${xx}" cy="${y(st.median)}" r="4"><title>${esc(label)}</title></circle>`);
      });
      parts.push('</g>');
    });
    $('export-svg').disabled=$('export-png').disabled=!visible.length;
    svg.setAttribute('viewBox',`0 0 ${width} 280`);
    svg.setAttribute('fill','currentColor');
    svg.innerHTML=visible.length?parts.join(''):text(width/2,140,'所有系列已隐藏，点击图例恢复');
  }
  function filterCoverage() {
    $('detail').hidden=true;
    if ($('coverage').open) renderCoverage();
    else $('coverage').open=true;
  }
  function renderCoverage() {
    const filter=$('status-filter').value, rows=[];
    records.forEach((r,i)=>{
      if (filter!=='all' && (r.status==='pass')!==(filter==='pass')) return;
      const tone=r.status==='pass'?'good':failed(r)?'bad':'warn';
      rows.push([...runCell(r),esc(pointLabel(r)),trialLabel(r),
        `<b class="${tone}">${esc(status(r.status))}</b>`,`<div class="reason">${esc(r.reason)}</div>`,
        `<button data-row="${i}">详情</button>`]);
    });
    const pointRows=[];
    coverage.forEach((p,i)=>{
      if (filter!=='all' && (p.status==='pass')!==(filter==='pass')) return;
      const cells=[pointLabel(p),p.planned,p.passed,p.failed,p.running,p.not_run,p.check_failures,
        status(p.status||p.run_state)].map(esc);
      pointRows.push([...runCell(p),...cells,p.task_id?`<button data-cause="${i}">${esc(taskLabel(p))}</button>`:'']);
    });
    $('coverage-table').innerHTML=(pointRows.length?table(
      [...runHeader,'测试条件','计划次数','通过','失败','执行中','未执行','独立校验失败','状态','查看原因'],pointRows):'')+
      (rows.length?table([...runHeader,'测试条件','本条件下第几次测量','状态','原因',''],rows):
      (records.length?'当前筛选没有匹配的记录。':'无覆盖记录，计划范围未知。'));
  }
  let redrawTrials;
  function showCause(point) {
    const run=sourceRun(point), check=run.checks[point.point_id];
    if (point.task_id!==check?.id) {
      showDetail(causeRow(point),false);
      return;
    }
    const detail=$('detail'), job=jobIndex.get(run.run_id).get(check.id);
    redrawTrials=null;
    detail.innerHTML=`<h2>独立正确性校验 · ${detailTitle(point)}</h2><p>${esc(join([status(check.status),check.reason]))}</p>`;
    if (failed(check)) appendLogs(detail,run,job);
    $('coverage').after(detail);
    detail.hidden=false;
    detail.focus();
  }
  function appendLogs(target,run,job) {
    for (const p of job.processes) {
      const log=run.logs[p.log], block=document.createElement('details');
      const title=document.createElement('summary'), pre=document.createElement('pre');
      title.textContent=join(['PE '+p.pe,p.returncode!=null?'退出码 '+p.returncode:null,'进程日志',log?.truncated?'已截断，全文见结果目录':null]);
      pre.textContent=log?.text.split('\n').filter(line=>!line.startsWith('BENCH_RESULT ')).join('\n').trim()
        || (log?'无额外日志。':'未收录日志，请查阅结果目录。');
      block.append(title,pre);
      target.append(block);
    }
  }
  function measurementCheck({worker,rank,status:result,validation:v,details:d,execution}) {
    // P2P marks received payload as not_applicable after checking the untouched destination.
    const nonReceiver=worker==='p2p' && result==='pass' && v.status==='not_applicable';
    const emptyTeamSlot=isTeam(worker) && v.status==='pass' && !v.checked_messages;
    if (nonReceiver || emptyTeamSlot)
      return ['通过','无接收消息，目标区未被改写'];
    if (v.status!=='pass') return [status(v.status),'—'];
    if (worker==='atomic') {
      if (rank===execution.peer) return ['通过','目标端最终值 · '+fmt(d.checked_batch_slots)+' 个槽位'];
      return ['通过',join(['发起端完成组数 '+fmt(d.completed_groups),d.has_old?'最后一组最后一槽的旧值 '+fmt(d.last_old_bits):null])];
    }
    return ['通过',join(['接收数据 '+fmt(v.checked_bytes)+' B（'+fmt(v.checked_messages)+' 条消息）',
      d.checked_signals?'信号 '+fmt(d.checked_signals)+' 个':null])];
  }
  function showDetail(p,point) {
    const detail=$('detail'), key=pointKey(p);
    const rows=point?groups.get(key).filter(r=>r.status==='pass'):[p];
    const run=sourceRun(p);
    detail.innerHTML=`<div class="line"><h2>${detailTitle(p)}</h2>
      <button>本测试点原始 CSV</button></div>`;
    detail.querySelector('button').onclick=()=>exportCSV(groups.get(key),'evidence');
    if (point) {
      const trials=document.createElement('div');
      detail.append(trials);
      redrawTrials=()=>{
        const st=statisticsInUnit(p);
        const columns=isTeam(p.case)?[metric,...teamDetails]:[metric];
        const metrics=columns.map(selectedMetric);
        // Team summaries label the archived diagnostic rate as payload_rate.
        const fields=metrics.map(k=>k.replace(/^payload_rate_/,'diagnostic_'));
        trials.innerHTML=`<p>该测试点的独立正确性校验${esc(status(run.checks[p.point_id]?.status || 'not_requested'))} · ${esc(metricName())} · N=${st.n}${st.n>1?' · Q1 '+fmt(st.q1)+' · Q3 '+fmt(st.q3):''}</p>`+
          '<div class="scroll">'+table(['本条件下第几次测量',...metrics.map(metricName),''],rows.map((r,i)=>[
            trialLabel(r),...fields.map(k=>esc(fmt(r.metrics[k]))),
            `<button data-trial="${i}">查看 PE</button>`]))+'</div>';
      };
      redrawTrials();
    } else redrawTrials=null;
    const body=document.createElement('div');
    detail.append(body);
    function show(i) {
      const r=rows[i];
      body.innerHTML=`<p>${esc(trialLabel(r))} · ${esc(join([status(r.status),r.reason]))}</p>`;
      if (r.ranks?.length) {
        const cores=(r.directions||[]).flatMap(d=>(d.cores||[]).map(c=>[
          esc(d.direction_id),esc(c.core_id),esc(fmt(c.duration_us))]));
        if (cores.length) body.insertAdjacentHTML('beforeend','<div class="scroll">'+
          table(['方向','核编号',trialLabel(r)+' · '+run.plan.plan.config.measurement.iterations+' 轮合计 (µs)'],cores)+'</div>');
        const directional=r.ranks.some(s=>s.timing?.directions?.length);
        body.insertAdjacentHTML('beforeend','<div class="scroll">'+
          table(['PE',directional?'方向 / 最大核周期数':'计时周期数','本次测量校验结果','校验内容'],r.ranks.map(s=>{
            const cycles=directional?s.timing?.directions?.map(d=>d.direction_id+' / '+fmt(d.total_cycles)).join(', '):s.timing?.total_cycles;
            return [s.rank,cycles,...measurementCheck(s)].map(v=>esc(fmt(v)));
          }))+'</div>');
      }
      if (failed(r)) appendLogs(body,run,jobIndex.get(run.run_id).get(r.id));
    }
    show(0);
    detail.onclick=e=>{if (e.target.hasAttribute('data-trial')) show(+e.target.dataset.trial);};
    (point?$('results'):$('coverage')).after(detail);
    detail.hidden=false;
    detail.focus();
  }
  function download(blob,name) {
    const url=URL.createObjectURL(blob),a=document.createElement('a');
    a.href=url;a.download=name;a.click();
    setTimeout(()=>URL.revokeObjectURL(url),3000);
  }
  function exportCSV(rows,name) {
    const keys=unique(rows.flatMap(Object.keys));
    const cell=value=>{
      let text=value==null?'':typeof value==='object'?JSON.stringify(value):String(value);
      if(typeof value==='string'&&/^\s*[=+@\-\t\r]/.test(text)) text="'"+text;
      return '"'+text.replace(/"/g,'""')+'"';
    };
    download(new Blob(['\ufeff'+keys.map(cell).join(',')+'\r\n'+rows.map(r=>keys.map(k=>cell(r[k])).join(',')).join('\r\n')],
      {type:'text/csv;charset=utf-8'}),'shmem-'+name+'.csv');
  }
  function exportPlot(png) {
    const svg=$('plot'), width=svg.viewBox.baseVal.width, style=getComputedStyle($('benchmark-report'));
    const wrap=new RegExp('.{1,'+Math.floor((width-32)/13)+'}','gsu');
    const labels=[$('heading').textContent+' · '+$('chart-title').textContent,$('conditions').textContent,scope];
    let y=22, text='';
    function label(value,color) {
      for (const line of value.match(wrap)) {
        text+=`<text x="14" y="${y}" fill="${color}">${esc(line)}</text>`;
        y+=19;
      }
    }
    for (const t of labels) if (t) label(t,style.color);
    series.forEach(({label:name,color,points},i)=>{
      if (!shown(i)) return;
      const counts=points.map(p=>statisticsInUnit(p).n);
      label(join([name,'N='+(unique(counts).length===1?counts[0]:counts.join(','))]),color);
    });
    const height=y+288;
    const xml=`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" color="${style.color}" fill="currentColor" font-family="sans-serif" font-size="12"><rect width="100%" height="100%" fill="${style.backgroundColor}"/>${text}<g transform="translate(0 ${height-292})">${svg.innerHTML}</g></svg>`;
    const blob=new Blob([xml],{type:'image/svg+xml;charset=utf-8'});
    if (!png) return download(blob,'shmem-chart.svg');
    const image=new Image(), url=URL.createObjectURL(blob);
    image.onload=()=>{
      const canvas=document.createElement('canvas');
      canvas.width=width*2;canvas.height=height*2;
      canvas.getContext('2d').drawImage(image,0,0,canvas.width,canvas.height);
      canvas.toBlob(result=>download(result,'shmem-chart.png'));
      URL.revokeObjectURL(url);
    };
    image.onerror=()=>{URL.revokeObjectURL(url);$('legend').append('PNG 导出失败，请尝试 SVG。');};
    image.src=url;
  }

  overview();
  if (summaries.length) {
    $('filters').onchange=refresh;
    $('bandwidth-unit').onclick=()=>{
      binary=!binary;
      $('bandwidth-unit').setAttribute('aria-pressed',String(binary));
      renderTable();
      draw();
      if (!$('detail').hidden) redrawTrials?.();
    };
    $('core-times').ontoggle=renderCores;
    $('core-point').onchange=()=>{
      $('detail').hidden=true;
      renderCores();
    };
    $('core-csv').onclick=()=>exportCSV(coreRows(),'core-times');
    $('trend').ontoggle=draw;
    refresh();
    window.addEventListener('resize',draw);
  } else {
    $('results').hidden=true;
    const c=runs.length===1?runs[0].plan?.plan?.config:null;
    const names=c?caseLabel(c):unique(records.map(r=>caseLabel(sourceRun(r).plan.plan.config))).join(' / ');
    $('heading').textContent=join([names,c?.engine?.toUpperCase(),c?.operation,'无有效测量']);
    $('conditions').textContent='没有可统计的指标，请检查执行覆盖与运行环境。';
  }
  $('benchmark-report').addEventListener('click',e=>{
    const b=e.target.closest('button');
    if (!b) return;
    if (b.hasAttribute('data-point')) showDetail(points[b.dataset.point],true);
    if (b.hasAttribute('data-cause')) showCause(coverage[b.dataset.cause]);
    if (b.hasAttribute('data-row')) showDetail(records[b.dataset.row],false);
    if (b.hasAttribute('data-series')) {
      b.setAttribute('aria-pressed',b.getAttribute('aria-pressed')!=='true');
      draw();
    }
  });
  $('coverage').ontoggle=()=>{if ($('coverage').open) renderCoverage();};
  $('status-filter').onchange=filterCoverage;
  $('raw-csv').hidden=!records.length;
  $('export-csv').onclick=()=>exportCSV(statisticsCSV(),'explore');
  $('coverage-csv').onclick=()=>exportCSV(coverage,'coverage');
  $('raw-csv').onclick=()=>exportCSV(records,'evidence');
  $('export-svg').onclick=()=>exportPlot(false);
  $('export-png').onclick=()=>exportPlot(true);
})();
