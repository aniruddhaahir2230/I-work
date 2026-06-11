const uploadInput   = document.getElementById('upload-input');
const uploadZone    = document.getElementById('upload-zone');
const previewCont   = document.getElementById('preview-container');
const previewImg    = document.getElementById('preview-img');
const predictBtn    = document.getElementById('predict-btn');
const loaderOverlay = document.getElementById('loader-overlay');
const resultSection = document.getElementById('result-section');

let selectedFile  = null;
let webcamStream  = null;
let capturedImage = null;

if (uploadZone) {
  uploadZone.addEventListener('click', () => uploadInput.click());

  uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('dragover');
  });

  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));

  uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) handleFileSelect(file);
  });
}

if (uploadInput) {
  uploadInput.addEventListener('change', () => {
    if (uploadInput.files[0]) handleFileSelect(uploadInput.files[0]);
  });
}

function handleFileSelect(file) {
  selectedFile  = file;
  capturedImage = null;
  const reader  = new FileReader();
  reader.onload = (e) => {
    previewImg.src     = e.target.result;
    previewCont.style.display = 'block';
  };
  reader.readAsDataURL(file);
}

async function predict() {
  if (!selectedFile && !capturedImage) {
    showToast('Please select or capture an image first.', 'warning');
    return;
  }

  showLoader(true);

  try {
    let response;

    if (selectedFile) {
      const formData = new FormData();
      formData.append('file', selectedFile);
      response = await fetch('/predict', { method: 'POST', body: formData });
    } else {
      response = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: capturedImage })
      });
    }

    const data = await response.json();

    if (data.error) {
      showToast(data.error, 'error');
    } else {
      renderResult(data);
    }
  } catch (err) {
    showToast('Prediction failed. Is the server running?', 'error');
  } finally {
    showLoader(false);
  }
}

function renderResult(data) {
  if (!resultSection) return;

  const imgSrc = previewImg ? previewImg.src : '';
  const conf   = data.confidence;

  resultSection.innerHTML = `
    <div class="result-card fade-in">
      <img src="${imgSrc}" class="result-image" alt="Predicted fruit">
      <div class="result-body">
        <p class="result-label">Detected Fruit</p>
        <p class="result-fruit">${data.predicted_class}</p>

        <p class="result-label">Confidence</p>
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:1.5rem;">
          <div class="confidence-bar-wrap" style="flex:1;">
            <div class="confidence-bar" id="conf-bar" style="width:0%"></div>
          </div>
          <span class="confidence-pill">${conf}%</span>
        </div>

        <div style="display:flex; gap:10px; flex-wrap:wrap; margin-bottom:1.5rem;">
          <span class="meta-chip">
            <svg width="12" height="12" fill="currentColor" viewBox="0 0 16 16"><path d="M8 3.5a.5.5 0 0 0-1 0V9a.5.5 0 0 0 .252.434l3.5 2a.5.5 0 0 0 .496-.868L8 8.71z"/><path d="M8 16A8 8 0 1 0 8 0a8 8 0 0 0 0 16m7-8A7 7 0 1 1 1 8a7 7 0 0 1 14 0"/></svg>
            ${data.timestamp}
          </span>
          <span class="meta-chip">
            <svg width="12" height="12" fill="currentColor" viewBox="0 0 16 16"><path d="M4 0h5.293A1 1 0 0 1 10 .293L13.707 4a1 1 0 0 1 .293.707V14a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V2a2 2 0 0 1 2-2m5.5 1.5v2a1 1 0 0 0 1 1h2z"/></svg>
            ${data.filename}
          </span>
        </div>

        <button class="btn-secondary-custom" onclick="resetForm()">
          Try Another Image
        </button>
      </div>
    </div>
  `;

  resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

  setTimeout(() => {
    const bar = document.getElementById('conf-bar');
    if (bar) bar.style.width = conf + '%';
  }, 100);
}

function resetForm() {
  selectedFile     = null;
  capturedImage    = null;
  if (uploadInput) uploadInput.value = '';
  if (previewCont) previewCont.style.display = 'none';
  if (previewImg)  previewImg.src = '';
  if (resultSection) resultSection.innerHTML = '';
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function showLoader(show) {
  if (!loaderOverlay) return;
  if (show) loaderOverlay.classList.add('active');
  else loaderOverlay.classList.remove('active');
}

function showToast(message, type = 'info') {
  const existing = document.querySelector('.toast-msg');
  if (existing) existing.remove();

  const toast = document.createElement('div');
  toast.className = 'toast-msg';
  const colors = { warning: '#ffd93d', error: '#f76a6a', info: '#7c6af7' };
  toast.style.cssText = `
    position:fixed; bottom:24px; right:24px; z-index:10000;
    background: #16161f; border: 1px solid ${colors[type] || '#7c6af7'}40;
    color: ${colors[type] || '#e8e8f0'}; padding: 12px 20px;
    border-radius: 10px; font-size: 0.88rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    animation: fadeUp 0.3s forwards;
  `;
  toast.textContent = message;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

function openWebcam() {
  const modal = new bootstrap.Modal(document.getElementById('webcamModal'));
  modal.show();

  const video = document.getElementById('webcam-video');
  navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })
    .then((stream) => {
      webcamStream = stream;
      video.srcObject = stream;
      video.play();
    })
    .catch(() => showToast('Camera access denied.', 'error'));
}

function captureWebcam() {
  const video  = document.getElementById('webcam-video');
  const canvas = document.getElementById('webcam-canvas');
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  capturedImage = canvas.toDataURL('image/jpeg', 0.9);
  selectedFile  = null;

  stopWebcam();
  bootstrap.Modal.getInstance(document.getElementById('webcamModal')).hide();

  if (previewImg)  previewImg.src = capturedImage;
  if (previewCont) previewCont.style.display = 'block';
  showToast('Image captured! Click Predict.', 'info');
}

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
}

document.getElementById('webcamModal')?.addEventListener('hidden.bs.modal', stopWebcam);

if (predictBtn) predictBtn.addEventListener('click', predict);