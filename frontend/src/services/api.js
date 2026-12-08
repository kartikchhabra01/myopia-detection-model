import axios from 'axios';

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api',
  timeout: 120000,
});

export async function getHealth() {
  const { data } = await api.get('/health');
  return data;
}

export async function getModelInfo() {
  const { data } = await api.get('/model-info');
  return data;
}

export async function requestPrediction(file) {
  const { data } = await api.post('/predict', file, {
    headers: { 'Content-Type': file.type },
  });
  return data;
}

export function apiMessage(error) {
  return error?.response?.data?.detail || error?.message || 'The analysis could not be completed.';
}
