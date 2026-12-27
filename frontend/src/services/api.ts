const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const WS_BASE = API_BASE.replace(/^http/, "ws");

export interface DashboardStatus {
  fps: number;
  latency_ms: number;
  p95_latency_ms?: number;
  detections: number;
  tracks: number;
  tracking: boolean;
  camera: number | null;
  status: string;
  running: boolean;
  error: string | null;
}

export interface CameraStartRequest {
  camera_index: number;
  tracking: boolean;
  confidence: number;
  device: string;
}

export interface DetectionHistory {
  event_id: number;
  timestamp: string;
  image_width: number;
  image_height: number;
  detection_count: number;
  inference_latency_ms: number;
  fps: number;
  tracking_enabled: boolean;
  detection_id?: number;
  track_id?: number | null;
  class_name?: string;
  confidence?: number;
  x1?: number;
  y1?: number;
  x2?: number;
  y2?: number;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });

  if (!response.ok) {
    const message = await response.text();
    throw new Error(`API ${response.status}: ${message}`);
  }

  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; service: string }>("/api/health"),

  status: () => request<DashboardStatus>("/api/status"),

  startCamera: (config: CameraStartRequest) =>
    request<{ status: string }>("/api/camera/start", {
      method: "POST",
      body: JSON.stringify(config),
    }),

  stopCamera: () =>
    request<{ status: string }>("/api/camera/stop", {
      method: "POST",
    }),

  history: (limit = 50) =>
    request<DetectionHistory[]>(`/api/history?limit=${limit}`),

  frameUrl: () => `${API_BASE}/api/live/frame?t=${Date.now()}`,

  websocketUrl: () => `${WS_BASE}/ws/metrics`,
};

export { API_BASE };
