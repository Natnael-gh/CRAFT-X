const galleryImage = document.querySelector('#gallery-image');
const galleryLabel = document.querySelector('#gallery-label');
const dialog = document.querySelector('#image-dialog');
const dialogImage = document.querySelector('#dialog-image');
let example = 1;

function showExample(n) {
  example = ((n - 1 + 6) % 6) + 1;
  galleryImage.src = `assets/attention_${example}.webp`;
  galleryImage.alt = `Example ${example}: baggage scan, CLIP image attention, and adapted DINO attention displayed side by side`;
  galleryLabel.textContent = `Example ${example} of 6`;
  for (const dot of document.querySelectorAll('[data-example]')) {
    const active = Number(dot.dataset.example) === example;
    dot.classList.toggle('current', active);
    if (active) dot.setAttribute('aria-current', 'true');
    else dot.removeAttribute('aria-current');
  }
}
document.querySelector('#prev-example').addEventListener('click', () => showExample(example - 1));
document.querySelector('#next-example').addEventListener('click', () => showExample(example + 1));
document.querySelectorAll('[data-example]').forEach(dot => dot.addEventListener('click', () => showExample(Number(dot.dataset.example))));
document.querySelector('#zoom-example').addEventListener('click', () => {
  dialogImage.src = galleryImage.src;
  dialogImage.alt = galleryImage.alt;
  dialog.showModal();
});
document.querySelector('#close-dialog').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
document.addEventListener('keydown', event => {
  if (dialog.open || !document.querySelector('#attention').contains(document.activeElement)) return;
  if (event.key === 'ArrowRight') { showExample(example + 1); event.preventDefault(); }
  if (event.key === 'ArrowLeft') { showExample(example - 1); event.preventDefault(); }
});

const copy = document.querySelector('#copy-citation');
copy.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(document.querySelector('#citation').textContent);
    copy.textContent = 'Copied';
    setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 1800);
  } catch { copy.textContent = 'Select text to copy'; }
});

try {
  const response = await fetch('results.json');
  if (!response.ok) throw new Error(`results.json: ${response.status}`);
  const results = await response.json();
  const table = document.querySelector('#results-table');
  const body = table.tBodies[0];
  function mean(values) { return (Math.round(values.reduce((a,b) => a + b, 0) * 100 / values.length) / 100).toFixed(2); }
  function render(metric) {
    table.caption.textContent = `Cross-dataset ${metric === 'accuracy' ? 'accuracy' : 'macro-F1'} (%) in the research manuscript.`;
    body.replaceChildren();
    for (const method of results.methods) {
      const row = document.createElement('tr');
      if (method.name === 'CRAFT-X (DINOv2)') row.className = 'focus';
      const title = document.createElement('th');
      title.scope = 'row';
      title.append(document.createTextNode(method.name));
      const group = document.createElement('small');
      group.textContent = method.group;
      title.append(group);
      row.append(title);
      for (const value of method[metric]) {
        const cell = document.createElement('td');
        cell.textContent = value.toFixed(2);
        row.append(cell);
      }
      const average = document.createElement('td');
      average.textContent = mean(method[metric]);
      row.append(average);
      body.append(row);
    }
  }
  document.querySelectorAll('[data-metric]').forEach(button => button.addEventListener('click', () => {
    document.querySelectorAll('[data-metric]').forEach(b => {
      const active = b === button;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', active);
    });
    render(button.dataset.metric);
  }));
  render('macro_f1');
} catch (error) {
  console.warn('Static manuscript table remains available:', error);
  document.querySelectorAll('[data-metric]').forEach(button => { button.disabled = true; });
}
