'use strict';
(() => {
  let dataset = 'asn', allMethods = false, sample = 'vase5';
  const results=window.PAPER_RESULTS;
  const SYMMETRY_METHOD='Sym3D-AD (symm-only)';
  const TRAINING_FREE_METHODS=[SYMMETRY_METHOD,'Curvature'];
  const categorySelect=document.getElementById('category');
  function populateCategories(value='mean') {
    categorySelect.replaceChildren();
    const option=document.createElement('option');option.value='mean';option.textContent='All categories · mean';categorySelect.append(option);
    results[dataset].categories.forEach((name,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=name;categorySelect.append(o);});
    categorySelect.value=[...categorySelect.options].some(o=>o.value===value)?value:'mean';
  }
  function renderResultRows(targetId, names, data, index) {
    const best = {
      p: Math.max(...names.map(name => data.methods[name].p?.[index] ?? -1)),
      o: Math.max(...names.map(name => data.methods[name].o?.[index] ?? -1))
    };
    const tbody = document.getElementById(targetId);
    tbody.replaceChildren();
    for (const name of names) {
      const row = document.createElement('tr');
      row.dataset.method = name;
      if (name === 'Sym3D-AD' || name === SYMMETRY_METHOD) row.className = 'ours';
      const method = document.createElement('td');
      method.textContent = name === 'Curvature' ? 'CASL (curvature-only)' : name;
      if (name === 'Sym3D-AD') {
        const badge = document.createElement('span');
        badge.className = 'method-badge';
        badge.textContent = 'fusion';
        method.append(badge);
      }
      row.append(method);
      for (const metric of ['p', 'o']) {
        const td = document.createElement('td');
        const value = data.methods[name][metric]?.[index];
        if (value == null) td.textContent = '—';
        else {
          const cell = document.createElement('span');
          cell.className = 'score-cell' + (value === best[metric] ? ' best' : '');
          cell.textContent = value.toFixed(3);
          td.append(cell);
        }
        row.append(td);
      }
      tbody.append(row);
    }
  }
  function renderResults() {
    const data = results[dataset];
    const index = categorySelect.value === 'mean' ? data.categories.length : Number(categorySelect.value);
    let names = ['Sym3D-AD', 'CASL', 'PO3AD'];
    if (allMethods) {
      names = ['Sym3D-AD', ...Object.keys(data.methods)
        .filter(name => name !== 'Sym3D-AD' && !TRAINING_FREE_METHODS.includes(name))
        .sort((a, b) => (data.methods[b].p?.[index] ?? -1) - (data.methods[a].p?.[index] ?? -1))];
    }
    renderResultRows('result-body', names.filter(name => data.methods[name]), data, index);
    renderResultRows('training-free-body', TRAINING_FREE_METHODS, data, index);
    for (const metric of ['p', 'o']) {
      const cell = document.getElementById(`symmetry-delta-${metric}`);
      const symmetry = data.methods[SYMMETRY_METHOD][metric]?.[index];
      const curvature = data.methods.Curvature[metric]?.[index];
      cell.className = '';
      if (symmetry == null || curvature == null) cell.textContent = '—';
      else {
        const difference = Number((symmetry - curvature).toFixed(3));
        cell.textContent = (difference > 0 ? '+' : '') + difference.toFixed(3);
        cell.className = difference > 0 ? 'difference-positive' : difference < 0 ? 'difference-negative' : '';
      }
    }
    document.getElementById('dataset-context').textContent = dataset === 'asn'
      ? 'Clean synthetic shapes · 40 categories · Paper Tables 1–2'
      : 'Dense real scans · 12 categories · Paper Tables 3–4 · No average gain over CASL';
    const button = document.getElementById('all-methods');
    button.textContent = allMethods ? 'Show key comparisons' : 'Show other comparison methods';
    button.setAttribute('aria-expanded', String(allMethods));
  }
  document.querySelectorAll('[data-dataset]').forEach(btn=>btn.addEventListener('click',()=>{dataset=btn.dataset.dataset;document.querySelectorAll('[data-dataset]').forEach(b=>{const active=b===btn;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});populateCategories();renderResults();}));
  categorySelect.addEventListener('change',renderResults);
  document.getElementById('all-methods').addEventListener('click',()=>{allMethods=!allMethods;renderResults();});
  function renderGallery() {
    const labels=[['input','Input geometry','Depth-shaded'],['casl','CASL','Learned baseline'],['symmetry',SYMMETRY_METHOD,'Training-free prior'],['fusion','Sym3D-AD','Fused score'],['gt','Ground truth','Red marks the defect']];
    const grid=document.getElementById('comparison-grid');
    labels.forEach(([id,title,desc],index)=>{
      let figure=grid.children[index];
      if(!figure){
        figure=document.createElement('figure');
        figure.className='comparison-item'+(id==='fusion'?' fusion':'');
        const wrapper=document.createElement('button');wrapper.type='button';wrapper.className='image-wrap';
        const img=document.createElement('img');img.width=340;img.height=370;
        img.loading='eager';img.decoding='async';wrapper.append(img);
        const caption=document.createElement('figcaption');caption.className='comparison-label';
        figure.append(wrapper,caption);grid.append(figure);
      }
      const img=figure.querySelector('img');
      const src=`assets/${sample}-${id}.png`;
      if(img.getAttribute('src')!==src)img.src=src;
      const imageButton=figure.querySelector('.image-wrap');
      imageButton.dataset.zoom=src;
      imageButton.dataset.caption=`${sample} · ${title} — ${desc}.`;
      imageButton.setAttribute('aria-label',`Enlarge ${sample}: ${title}`);
      img.alt=`${sample}: ${title} — ${desc}.`;
      const caption=figure.querySelector('figcaption');caption.textContent=title;
      const small=document.createElement('small');small.textContent=desc;caption.append(small);
    });
    const rescue=sample==='bottle0'||sample==='vase5';
    document.getElementById('case-label').textContent=rescue?'Baseline mislocalization':'Both branches respond';
    document.getElementById('sample-caption').textContent=rescue?'CASL’s response is diffuse in this sample. The symmetry score localizes the structural irregularity, and fusion recovers the annotated defect. Colors represent relative scores, not probabilities.':'Both CASL and symmetry respond to the annotated defect in this sample. Fusion reinforces their overlapping response. Colors represent relative scores, not probabilities.';
  }
  document.querySelectorAll('[data-sample]').forEach(btn=>btn.addEventListener('click',()=>{sample=btn.dataset.sample;document.querySelectorAll('[data-sample]').forEach(b=>{b.classList.toggle('active',b===btn);b.setAttribute('aria-pressed',String(b===btn));});renderGallery();}));
  const dialog=document.getElementById('figure-dialog');
  const dialogStatus=document.getElementById('dialog-status');
  let dialogImage=document.getElementById('dialog-image'), dialogOpener=null, dialogRequest=0;
  const zoomImages=new Map();
  function prepareZoomImage(src, priority='low') {
    const cached=zoomImages.get(src);
    if(cached){
      if(priority==='high')cached.image.fetchPriority='high';
      return cached.ready;
    }
    const image=new Image();image.decoding='async';image.fetchPriority=priority;
    const ready=new Promise((resolve,reject)=>{
      image.onload=resolve;
      image.onerror=()=>reject(new Error('Image could not be loaded.'));
      image.src=src;
    }).then(()=>image.decode?.()).then(()=>image);
    const entry={image,ready};zoomImages.set(src,entry);
    ready.catch(()=>{if(zoomImages.get(src)===entry)zoomImages.delete(src);});
    return ready;
  }
  async function loadZoomImage(button, priority='low') {
    try {return await prepareZoomImage(button.dataset.zoom,priority);}
    catch(error){
      if(button.dataset.zoomFallback)return prepareZoomImage(button.dataset.zoomFallback,priority);
      throw error;
    }
  }
  function preloadZoom(button) {loadZoomImage(button).catch(()=>{});}
  for(const eventName of ['pointerover','focusin'])document.addEventListener(eventName,event=>{
    const button=event.target.closest('[data-zoom]');
    if(button)preloadZoom(button);
  });
  document.addEventListener('click',async event=>{
    const button=event.target.closest('[data-zoom]');
    if(!button)return;
    const request=++dialogRequest, caption=button.dataset.caption;
    dialogOpener=button;
    dialogImage.hidden=true;
    dialogStatus.textContent='Loading image…';dialogStatus.hidden=false;
    document.getElementById('dialog-caption').textContent=caption;
    dialog.setAttribute('aria-busy','true');
    if(!dialog.open)dialog.showModal();
    try {
      const image=await loadZoomImage(button,'high');
      if(request!==dialogRequest||!dialog.open)return;
      image.id='dialog-image';image.alt=caption;image.hidden=false;
      if(image!==dialogImage)dialogImage.replaceWith(image);
      dialogImage=image;dialogStatus.hidden=true;
    } catch {
      if(request!==dialogRequest||!dialog.open)return;
      dialogStatus.textContent='Could not load this image. Close and try again.';
    } finally {
      if(request===dialogRequest)dialog.removeAttribute('aria-busy');
    }
  });
  dialog.querySelector('.dialog-close').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('click',e=>{if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();}});
  dialog.addEventListener('close',()=>{
    if(dialog.open)return;
    dialogRequest++;dialogImage.hidden=true;dialogStatus.hidden=true;
    dialog.removeAttribute('aria-busy');dialogOpener?.focus();
  });
  document.getElementById('copy-citation').addEventListener('click',async()=>{
    const text=document.getElementById('bibtex').textContent;
    let copied=false;
    try {await navigator.clipboard.writeText(text);copied=true;} catch {
      const area=document.createElement('textarea');area.value=text;area.style.cssText='position:fixed;left:-9999px;top:0';document.body.append(area);area.select();try{copied=document.execCommand('copy');}catch{}area.remove();
    }
    const button=document.getElementById('copy-citation');
    if(copied){button.textContent='Copied';document.getElementById('copy-status').textContent='BibTeX copied to clipboard.';setTimeout(()=>{button.textContent='Copy BibTeX';},2200);}
    else {const range=document.createRange();range.selectNodeContents(document.getElementById('bibtex'));const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);document.getElementById('copy-status').textContent='Citation selected. Copy with your browser’s copy command.';}
  });
  // Both panels share the same coordinates, sampling and camera. Only the
  // reference panel reads annotation labels; score colors use raw scores alone.
  const canvas = document.getElementById('point-cloud');
  const referenceCanvas = document.getElementById('ground-truth-cloud');
  const panels = [canvas, referenceCanvas].map(element => ({
    element, ctx: element.getContext('2d'), width: 0, height: 0
  }));
  const clouds = window.RESEARCH_CLOUDS;
  let cloud = window.RESEARCH_CLOUD;
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let yaw = cloud.initialView.yaw, pitch = cloud.initialView.pitch;
  let mode = 'symmetry', paused = true, dragging = false, visible = true;
  let highPercent = 5, emphasize = true, showPlane = false;
  let lastFrame = 0, dirty = true, scoreStyles = [], indices = [], rotated;
  let bounds = { minX: 0, maxX: 0, minY: 0, maxY: 0 };
  const rangeInput = document.getElementById('highlight-range');

  function updateDemoLabels() {
    const name = cloud.name;
    const full = cloud.fullPointCount.toLocaleString('en-US');
    const count = cloud.displayPointCount.toLocaleString('en-US');
    document.getElementById('demo-source').textContent = `${name} · Anomaly-ShapeNet. Raw mirror scores are computed on all ${full} points with the repository’s CPU implementation; ${count} uniformly sampled points are displayed in each panel. The initial view faces the high-score region and uses no annotation labels.`;
    const output = document.getElementById('highlight-output');
    output.textContent = `Top ${highPercent}%`;
    rangeInput.setAttribute('aria-valuetext', output.textContent);
    document.getElementById('score-view-title').textContent = mode === 'geometry' ? 'Input geometry' : 'Symmetry score';
    canvas.setAttribute('aria-label', `${name}: symmetry scores. Drag or use arrow keys to rotate both panels; space pauses rotation.`);
    referenceCanvas.setAttribute('aria-label', `${name}: ground-truth annotation in the same camera. Drag or use arrow keys to rotate both panels.`);
    document.querySelector('.color-legend').style.visibility = mode === 'symmetry' ? 'visible' : 'hidden';
    document.querySelectorAll('.viewer-annotation').forEach(el => { el.hidden = !showPlane; });
    rangeInput.disabled = !emphasize || mode === 'geometry';
    document.getElementById('emphasize-scores').disabled = mode === 'geometry';
  }

  function updateScoreStyles() {
    const cutoff = cloud.percentiles[String(100 - highPercent)];
    const upper = cloud.percentiles['99.5'];
    const fullScale = cloud.percentiles['98'];
    const mix = (a, b, v) => a.map((value, index) => Math.round(value + (b[index] - value) * v));
    scoreStyles = cloud.points.map(point => {
      const score = point[3];
      if (emphasize) {
        if (score < cutoff) return { color: 'rgba(106,124,138,.23)', size: 1.15 };
        const level = Math.sqrt(Math.max(0, Math.min(1, (score - cutoff) / Math.max(upper - cutoff, 1e-12))));
        const rgb = mix([224,151,45], [199,35,39], level);
        return { color: `rgba(${rgb.join(',')},.98)`, size: 2.3 + level * .55 };
      }
      const level = Math.max(0, Math.min(1, score / Math.max(fullScale, 1e-12)));
      const rgb = level < .5 ? mix([76,120,148], [221,164,72], level * 2) : mix([221,164,72], [199,35,39], (level - .5) * 2);
      return { color: `rgba(${rgb.join(',')},.82)`, size: 1.5 };
    });
    dirty = true;
  }

  function selectDemoCloud(name) {
    cloud = clouds[name];
    yaw = cloud.initialView.yaw;
    pitch = cloud.initialView.pitch;
    indices = cloud.points.map((_, index) => index);
    rotated = new Float32Array(cloud.points.length * 3);
    updateScoreStyles();
    updateDemoLabels();
  }

  function updateRotateButton() {
    const button = document.getElementById('rotate');
    button.setAttribute('aria-label', paused ? 'Resume rotation' : 'Pause rotation');
    button.setAttribute('aria-pressed', String(paused));
    button.querySelector('svg').innerHTML = paused ? '<path d="m7 4 8 6-8 6V4Z"/>' : '<path d="M7 5v10m6-10v10"/>';
  }
  document.getElementById('rotate').addEventListener('click', () => { paused = !paused; updateRotateButton(); dirty = true; });
  document.getElementById('demo-sample').addEventListener('change', event => selectDemoCloud(event.target.value));
  document.getElementById('emphasize-scores').addEventListener('change', event => {
    emphasize = event.target.checked; updateScoreStyles(); updateDemoLabels();
    document.querySelector('.gradient').classList.toggle('continuous', !emphasize);
  });
  rangeInput.addEventListener('input', () => { highPercent = Number(rangeInput.value); updateScoreStyles(); updateDemoLabels(); });
  document.getElementById('show-plane').addEventListener('change', event => { showPlane = event.target.checked; updateDemoLabels(); dirty = true; });
  document.getElementById('reset-view').addEventListener('click', () => {
    yaw = cloud.initialView.yaw; pitch = cloud.initialView.pitch; paused = true; updateRotateButton(); dirty = true;
  });
  document.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => {
    mode = button.dataset.mode;
    document.querySelectorAll('[data-mode]').forEach(other => { other.classList.toggle('active', other === button); other.setAttribute('aria-pressed', String(other === button)); });
    updateDemoLabels(); dirty = true;
  }));

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const panel of panels) {
      const rect = panel.element.getBoundingClientRect();
      panel.width = rect.width; panel.height = rect.height;
      const width = Math.round(rect.width * dpr), height = Math.round(rect.height * dpr);
      if (panel.element.width !== width || panel.element.height !== height) {
        panel.element.width = width; panel.element.height = height;
        panel.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    }
    dirty = true;
    if (rotated) draw();
  }
  const resizeObserver = new ResizeObserver(resize);
  panels.forEach(panel => resizeObserver.observe(panel.element));

  let startX = 0, startY = 0, startYaw = 0, startPitch = 0, dragKind = '';
  function endDrag() { dragging = false; panels.forEach(panel => panel.element.classList.remove('dragging')); }
  for (const panel of panels) {
    const element = panel.element;
    element.addEventListener('pointerdown', event => {
      dragging = true; dragKind = ''; startX = event.clientX; startY = event.clientY; startYaw = yaw; startPitch = pitch;
      element.classList.add('dragging');
      if (event.pointerType !== 'touch') element.setPointerCapture(event.pointerId);
    });
    element.addEventListener('pointermove', event => {
      if (!dragging) return;
      const dx = event.clientX - startX, dy = event.clientY - startY;
      if (event.pointerType === 'touch' && !dragKind) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) < 6) return;
        dragKind = Math.abs(dx) > Math.abs(dy) ? 'rotate' : 'scroll';
      }
      if (dragKind === 'scroll') return;
      yaw = startYaw + dx * .008; pitch = Math.max(-.9, Math.min(.9, startPitch + dy * .006)); dirty = true;
    });
    element.addEventListener('pointerup', endDrag);
    element.addEventListener('pointercancel', endDrag);
    element.addEventListener('lostpointercapture', endDrag);
    element.addEventListener('pointerleave', event => { if (!element.hasPointerCapture(event.pointerId)) endDrag(); });
    element.addEventListener('keydown', event => {
      if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown',' ','Home'].includes(event.key)) return;
      event.preventDefault();
      if (event.key === 'ArrowLeft') yaw -= .12;
      if (event.key === 'ArrowRight') yaw += .12;
      if (event.key === 'ArrowUp') pitch = Math.max(-.9, pitch - .1);
      if (event.key === 'ArrowDown') pitch = Math.min(.9, pitch + .1);
      if (event.key === ' ') { paused = !paused; updateRotateButton(); }
      if (event.key === 'Home') { yaw = cloud.initialView.yaw; pitch = cloud.initialView.pitch; }
      dirty = true;
    });
  }
  new IntersectionObserver(entries => { visible = entries[0].isIntersecting; dirty = true; }).observe(document.querySelector('.paired-viewers'));
  motion.addEventListener('change', event => { if (event.matches) { paused = true; updateRotateButton(); } });

  function draw() {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    bounds = { minX: Infinity, maxX: -Infinity, minY: Infinity, maxY: -Infinity };
    const rotate = (x, y, z) => {
      const rx = x * cy + z * sy, rz = -x * sy + z * cy;
      return [rx, y * cp - rz * sp, y * sp + rz * cp];
    };
    cloud.points.forEach((point, index) => {
      const result = rotate(point[0], point[1], point[2]);
      rotated.set(result, index * 3);
      bounds.minX = Math.min(bounds.minX, result[0]); bounds.maxX = Math.max(bounds.maxX, result[0]);
      bounds.minY = Math.min(bounds.minY, result[1]); bounds.maxY = Math.max(bounds.maxY, result[1]);
    });
    indices.sort((a, b) => rotated[b * 3 + 2] - rotated[a * 3 + 2]);
    const midX = (bounds.minX + bounds.maxX) / 2, midY = (bounds.minY + bounds.maxY) / 2;
    panels.forEach((panel, panelIndex) => {
      const {ctx, width, height} = panel;
      if (!width || !height) return;
      ctx.clearRect(0, 0, width, height);
      const scale = .79 * Math.min(width / Math.max(bounds.maxX - bounds.minX, .01), height / Math.max(bounds.maxY - bounds.minY, .01));
      const project = point => {
        const perspective = 3.8 / (3.8 + point[2]);
        return [width / 2 + (point[0] - midX) * scale * perspective, height / 2 - (point[1] - midY) * scale * perspective, perspective];
      };
      if (showPlane) {
        const ys = cloud.points.map(point => point[1]);
        const low = Math.min(...ys) - .05, high = Math.max(...ys) + .05;
        const plane = [[0,low,-.7],[0,low,.7],[0,high,.7],[0,high,-.7]].map(point => project(rotate(...point)));
        ctx.beginPath(); plane.forEach((point, index) => index ? ctx.lineTo(point[0],point[1]) : ctx.moveTo(point[0],point[1]));ctx.closePath();
        ctx.fillStyle = 'rgba(64,113,145,.025)';ctx.fill();ctx.strokeStyle = 'rgba(64,113,145,.27)';ctx.lineWidth = 1;ctx.stroke();
      }
      for (const index of indices) {
        const offset = index * 3;
        const point = project([rotated[offset], rotated[offset + 1], rotated[offset + 2]]);
        let style;
        if (panelIndex === 1) {
          style = cloud.points[index][4] ? { color: 'rgba(199,35,39,.98)', size: 2.65 } : { color: 'rgba(106,124,138,.23)', size: 1.15 };
        } else if (mode === 'geometry') {
          style = { color: 'rgba(65,105,131,.38)', size: 1.4 };
        } else style = scoreStyles[index];
        const size = style.size * point[2] * (width < 220 ? .8 : 1);
        ctx.fillStyle = style.color;
        ctx.fillRect(point[0] - size / 2, point[1] - size / 2, size, size);
      }
    });
  }
  function frame(time) {
    requestAnimationFrame(frame);
    if (document.hidden || !visible || time - lastFrame < 32) return;
    const elapsed = lastFrame ? Math.min(time - lastFrame, 80) : 32;lastFrame = time;
    if (!paused && !dragging) { yaw += elapsed * .0001; dirty = true; }
    if (dirty) { draw(); dirty = false; }
  }
  selectDemoCloud(cloud.name);
  populateCategories(); renderResults(); renderGallery(); updateRotateButton();
  resize();requestAnimationFrame(frame);
  // Load the remaining small comparison images ahead of sample switches.
  const comparisonPreloads=[];
  const preloadComparisons=()=>{
    for(const name of ['vase7','bowl3','bottle0','vase5']){
      for(const type of ['input','casl','symmetry','fusion','gt']){
        const img=new Image();img.decoding='async';img.src=`assets/${name}-${type}.png`;
        comparisonPreloads.push(img);
      }
    }
  };
  if('requestIdleCallback' in window)requestIdleCallback(preloadComparisons,{timeout:1500});
  else setTimeout(preloadComparisons,200);
  // Warm the full comparison near its section without competing with the hero.
  const fullComparison=document.querySelector('[data-zoom="assets/qualitative.webp"]');
  if('IntersectionObserver' in window){
    const observer=new IntersectionObserver(entries=>{
      if(entries.some(entry=>entry.isIntersecting)){preloadZoom(fullComparison);observer.disconnect();}
    },{rootMargin:'800px 0px'});
    observer.observe(document.getElementById('qualitative'));
  } else if('requestIdleCallback' in window)requestIdleCallback(()=>preloadZoom(fullComparison));
  else setTimeout(()=>preloadZoom(fullComparison),1500);
})();
