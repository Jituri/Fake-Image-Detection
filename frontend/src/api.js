const API_BASE = import.meta.env.VITE_API_BASE_URL || '';

async function parseError(res) {
  try {
    const data = await res.json();
    return data.detail || `Request failed (${res.status})`;
  } catch {
    return `Request failed (${res.status})`;
  }
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchModelComparison() {
  const res = await fetch(`${API_BASE}/api/models/comparison`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function predictMedia(file, mediaType, modelKey) {
  const form = new FormData();
  form.append('file', file);
  const endpoint = mediaType === 'video' ? '/api/predict/video' : '/api/predict/image';
  const res = await fetch(`${API_BASE}${endpoint}?model_key=${encodeURIComponent(modelKey)}`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchHistory(limit = 50) {
  const res = await fetch(`${API_BASE}/api/history?limit=${limit}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteHistoryItem(id) {
  const res = await fetch(`${API_BASE}/api/history/${id}`, { method: 'DELETE' });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function clearHistory() {
  const res = await fetch(`${API_BASE}/api/history`, { method: 'DELETE' });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

