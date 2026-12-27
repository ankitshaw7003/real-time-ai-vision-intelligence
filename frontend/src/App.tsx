import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Camera,
  CircleStop,
  Cpu,
  Gauge,
  Radar,
  RefreshCw,
  ShieldCheck,
  WifiOff,
  Zap,
  ScanEye,
  Layers3,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  api,
  type DashboardStatus,
  type DetectionHistory,
} from "./services/api";
import "./App.css";

type Workspace = "live" | "camera" | "performance";

const INITIAL_STATUS: DashboardStatus = {
  fps: 0,
  latency_ms: 0,
  p95_latency_ms: 0,
  detections: 0,
  tracks: 0,
  tracking: false,
  camera: null,
  status: "idle",
  running: false,
  error: null,
};

function normalizeStatus(data: Partial<DashboardStatus>): DashboardStatus {
  return {
    ...INITIAL_STATUS,
    ...data,
    fps: Number(data.fps ?? 0),
    latency_ms: Number(data.latency_ms ?? 0),
    p95_latency_ms: Number(data.p95_latency_ms ?? 0),
    detections: Number(data.detections ?? 0),
    tracks: Number(data.tracks ?? 0),
    tracking: Boolean(data.tracking ?? false),
    running: Boolean(data.running ?? false),
    error: data.error ?? null,
  };
}

function App() {
  const [workspace, setWorkspace] = useState<Workspace>("live");
  const [status, setStatus] = useState(INITIAL_STATUS);
  const [history, setHistory] = useState<DetectionHistory[]>([]);
  const [cameraIndex, setCameraIndex] = useState(0);
  const [confidence, setConfidence] = useState(0.45);
  const [tracking, setTracking] = useState(true);
  const [device, setDevice] = useState("auto");
  const [apiConnected, setApiConnected] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [error, setError] = useState("");
  const [chartData, setChartData] = useState<
    { time: string; fps: number; latency: number }[]
  >([]);

  const loadStatus = useCallback(async () => {
    try {
      const data = await api.status();
      setStatus(normalizeStatus(data));
      setApiConnected(true);
    } catch (err) {
      setApiConnected(false);
      setError(err instanceof Error ? err.message : "API unavailable");
    }
  }, []);

  const loadHistory = useCallback(async () => {
    try {
      const data = await api.history(50);
      setHistory(Array.isArray(data) ? data : []);
    } catch {
      setHistory([]);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
    void loadHistory();

    const timer = window.setInterval(() => {
      void loadStatus();
      void loadHistory();
    }, 2000);

    return () => window.clearInterval(timer);
  }, [loadStatus, loadHistory]);

  useEffect(() => {
    let socket: WebSocket | null = null;
    let retryTimer: number | undefined;
    let disposed = false;

    const connect = () => {
      if (disposed) return;

      socket = new WebSocket(api.websocketUrl());

      socket.onopen = () => setWsConnected(true);

      socket.onmessage = (event) => {
        try {
          const raw = JSON.parse(event.data);
          const telemetry = raw.data ?? raw.metrics ?? raw;
          const next = normalizeStatus(telemetry);

          setStatus((previous) => ({ ...previous, ...next }));

          setChartData((previous) => [
            ...previous.slice(-39),
            {
              time: new Date().toLocaleTimeString(),
              fps: next.fps,
              latency: next.latency_ms,
            },
          ]);
        } catch {
          setError("Unable to parse telemetry message");
        }
      };

      socket.onerror = () => setWsConnected(false);

      socket.onclose = () => {
        setWsConnected(false);
        if (!disposed) {
          retryTimer = window.setTimeout(connect, 3000);
        }
      };
    };

    connect();

    return () => {
      disposed = true;
      if (retryTimer) window.clearTimeout(retryTimer);
      socket?.close();
    };
  }, []);

  const startCamera = async () => {
    setError("");

    try {
      await api.startCamera({
        camera_index: cameraIndex,
        tracking,
        confidence,
        device,
      });
      await loadStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Camera start failed");
    }
  };

  const stopCamera = async () => {
    setError("");

    try {
      await api.stopCamera();
      await loadStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Camera stop failed");
    }
  };

  const navItems = [
    { id: "live" as const, label: "Live Intelligence", icon: Activity },
    { id: "camera" as const, label: "Camera System", icon: Camera },
    { id: "performance" as const, label: "Performance", icon: Gauge },
  ];

  return (
    <main className="dashboard">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><Radar size={27} /></div>
          <div>
            <h1>TRAINLYZE</h1>
            <span>VISION INTELLIGENCE</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav className="navigation">
          {navItems.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-item ${workspace === id ? "active" : ""}`}
              onClick={() => setWorkspace(id)}
              aria-current={workspace === id ? "page" : undefined}
            >
              <Icon size={19} />
              <span>{label}</span>
              <span className="nav-arrow">›</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <ShieldCheck size={19} />
          <div>
            <strong>AI Engine</strong>
            <span>YOLOv8 · ByteTrack</span>
          </div>
          <span className="online-dot" />
        </div>
      </aside>

      <section className="main-content">
        <header className="topbar">
          <div>
            <div className="eyebrow">REAL-TIME COMPUTER VISION / SYSTEM 01</div>
            <h2>
              {workspace === "live" && "Vision Command Center"}
              {workspace === "camera" && "Camera System"}
              {workspace === "performance" && "Performance Intelligence"}
            </h2>
          </div>

          <div className="connection-status">
            <span className={`status-dot ${apiConnected ? "green" : "red"}`} />
            API {apiConnected ? "CONNECTED" : "OFFLINE"}
            <span className={`status-dot ${wsConnected ? "green" : "red"}`} />
            WS {wsConnected ? "LIVE" : "RECONNECTING"}
          </div>
        </header>

        <div className="metrics-grid">
          <Metric icon={<Activity />} label="REAL-TIME FPS" value={status.fps.toFixed(1)} unit="FPS" color="cyan" />
          <Metric icon={<Cpu />} label="INFERENCE LATENCY" value={status.latency_ms.toFixed(1)} unit="MS" color="violet" />
          <Metric icon={<ScanEye />} label="OBJECT DETECTIONS" value={status.detections} unit="OBJECTS" color="blue" />
          <Metric icon={<ShieldCheck />} label="ACTIVE TRACKS" value={status.tracks} unit="TRACKS" color="orange" />
        </div>

        {workspace === "live" && (
          <>
            <div className="workspace-grid">
              <section className="panel live-panel">
                <PanelHeader kicker="CAMERA FEED" title="Live Detection Stream">
                  <span className={status.running ? "live-badge" : "idle-badge"}>
                    <span className="status-dot" /> {status.running ? "LIVE" : "STANDBY"}
                  </span>
                </PanelHeader>

                <CameraView running={status.running} cameraIndex={cameraIndex} />

                <div className="camera-actions">
                  <button className="primary-button" onClick={startCamera} disabled={status.running}>
                    <Camera size={17} /> Initialize Camera
                  </button>
                  <button className="stop-button" onClick={stopCamera} disabled={!status.running}>
                    <CircleStop size={17} /> Stop Stream
                  </button>
                  <button className="secondary-button" onClick={() => setWorkspace("camera")}>
                    Configure <Layers3 size={16} />
                  </button>
                </div>
              </section>

              <ConfigPanel
                cameraIndex={cameraIndex}
                setCameraIndex={setCameraIndex}
                device={device}
                setDevice={setDevice}
                confidence={confidence}
                setConfidence={setConfidence}
                tracking={tracking}
                setTracking={setTracking}
              />
            </div>

            <div className="charts-grid">
              <ChartPanel title="Inference Throughput" subtitle="LIVE FRAMES PER SECOND">
                <PerformanceChart data={chartData} dataKey="fps" color="#32e8d0" />
              </ChartPanel>
              <ChartPanel title="Inference Latency" subtitle="PROCESSING TIME · MS">
                <PerformanceChart data={chartData} dataKey="latency" color="#b38aff" />
              </ChartPanel>
            </div>

            <HistoryPanel history={history} refresh={loadHistory} />
          </>
        )}

        {workspace === "camera" && (
          <div className="camera-workspace">
            <section className="panel camera-management">
              <PanelHeader kicker="DEVICE MANAGEMENT" title="Camera Configuration">
                <Camera className="accent-icon" />
              </PanelHeader>

              <CameraView running={status.running} cameraIndex={cameraIndex} />

              <ConfigPanel
                cameraIndex={cameraIndex}
                setCameraIndex={setCameraIndex}
                device={device}
                setDevice={setDevice}
                confidence={confidence}
                setConfidence={setConfidence}
                tracking={tracking}
                setTracking={setTracking}
              />

              <div className="camera-actions">
                <button className="primary-button" onClick={startCamera} disabled={status.running}>
                  <Camera size={17} /> Start Camera
                </button>
                <button className="stop-button" onClick={stopCamera} disabled={!status.running}>
                  <CircleStop size={17} /> Stop Camera
                </button>
              </div>
            </section>

            <section className="panel device-info">
              <PanelHeader kicker="DEVICE STATUS" title="Camera Diagnostics" />
              <InfoRow label="Camera index" value={String(status.camera ?? cameraIndex)} />
              <InfoRow label="Stream state" value={status.running ? "Running" : "Idle"} />
              <InfoRow label="Detection engine" value="YOLOv8" />
              <InfoRow label="Tracking engine" value="ByteTrack" />
              <InfoRow label="Compute device" value={device.toUpperCase()} />
              <InfoRow label="Confidence threshold" value={`${Math.round(confidence * 100)}%`} />
              <InfoRow label="Tracking" value={tracking ? "Enabled" : "Disabled"} />
            </section>
          </div>
        )}

        {workspace === "performance" && (
          <>
            <div className="performance-summary">
              <Metric icon={<Zap />} label="CURRENT FPS" value={status.fps.toFixed(1)} unit="FRAMES / SEC" color="cyan" />
              <Metric icon={<Cpu />} label="CURRENT LATENCY" value={status.latency_ms.toFixed(1)} unit="MILLISECONDS" color="violet" />
              <Metric icon={<Gauge />} label="P95 LATENCY" value={(status.p95_latency_ms ?? 0).toFixed(1)} unit="MILLISECONDS" color="blue" />
              <Metric icon={<Radar />} label="TRACKING LOAD" value={status.tracks} unit="ACTIVE TRACKS" color="orange" />
            </div>

            <div className="charts-grid">
              <ChartPanel title="Inference Throughput" subtitle="LIVE FRAMES PER SECOND">
                <PerformanceChart data={chartData} dataKey="fps" color="#32e8d0" />
              </ChartPanel>
              <ChartPanel title="Inference Latency" subtitle="PROCESSING TIME · MS">
                <PerformanceChart data={chartData} dataKey="latency" color="#b38aff" />
              </ChartPanel>
            </div>

            <section className="panel performance-details">
              <PanelHeader kicker="RUNTIME TELEMETRY" title="Performance Diagnostics" />
              <InfoRow label="Camera service" value={status.running ? "Active" : "Standby"} />
              <InfoRow label="Detection count" value={String(status.detections)} />
              <InfoRow label="Active object tracks" value={String(status.tracks)} />
              <InfoRow label="Tracking pipeline" value={status.tracking ? "Enabled" : "Disabled"} />
              <InfoRow label="API connection" value={apiConnected ? "Healthy" : "Disconnected"} />
              <InfoRow label="WebSocket telemetry" value={wsConnected ? "Connected" : "Reconnecting"} />
              <InfoRow label="Runtime status" value={status.status} />
            </section>

            <HistoryPanel history={history} refresh={loadHistory} />
          </>
        )}

        {error && (
          <div className="error-banner">
            <WifiOff size={16} /> {error}
          </div>
        )}

        <footer>
          <span>TRAINLYZE AI VISION INTELLIGENCE SYSTEM</span>
          <span>YOLOv8 · OpenCV · ByteTrack · FastAPI</span>
        </footer>
      </section>
    </main>
  );
}

function Metric({
  icon,
  label,
  value,
  unit,
  color,
}: {
  icon: React.ReactNode;
  label: string;
  value: string | number;
  unit: string;
  color: string;
}) {
  return (
    <div className={`metric-card metric-${color}`}>
      <div className="metric-top">
        <span>{label}</span>
        <div className="metric-icon">{icon}</div>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-unit">{unit}</div>
    </div>
  );
}

function PanelHeader({
  kicker,
  title,
  children,
}: {
  kicker: string;
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="panel-header">
      <div>
        <div className="panel-kicker">{kicker}</div>
        <h3>{title}</h3>
      </div>
      {children}
    </div>
  );
}

function CameraView({
  running,
  cameraIndex,
}: {
  running: boolean;
  cameraIndex: number;
}) {
  return (
    <div className="camera-view">
      {running ? (
        <img
          src={api.frameUrl()}
          alt="Live annotated computer vision feed"
          onError={(event) => {
            event.currentTarget.style.opacity = "0.2";
          }}
        />
      ) : (
        <div className="camera-placeholder">
          <div className="camera-placeholder-icon"><Camera size={46} /></div>
          <h3>Vision Feed Offline</h3>
          <p>Initialize the camera to begin real-time detection.</p>
          <span>YOLOv8 · OpenCV · ByteTrack</span>
        </div>
      )}
      <div className="camera-overlay">
        <span>CAM {cameraIndex.toString().padStart(2, "0")}</span>
        <span>{running ? "● REC" : "○ NO SIGNAL"}</span>
      </div>
    </div>
  );
}

function ConfigPanel({
  cameraIndex,
  setCameraIndex,
  device,
  setDevice,
  confidence,
  setConfidence,
  tracking,
  setTracking,
}: {
  cameraIndex: number;
  setCameraIndex: (value: number) => void;
  device: string;
  setDevice: (value: string) => void;
  confidence: number;
  setConfidence: (value: number) => void;
  tracking: boolean;
  setTracking: (value: boolean) => void;
}) {
  return (
    <section className="panel config-panel">
      <PanelHeader kicker="SYSTEM CONFIGURATION" title="Inference Controls">
        <Cpu className="accent-icon" />
      </PanelHeader>

      <label>Camera Device</label>
      <select value={cameraIndex} onChange={(e) => setCameraIndex(Number(e.target.value))}>
        <option value={0}>Camera 0 · Default</option>
        <option value={1}>Camera 1 · Secondary</option>
        <option value={2}>Camera 2 · External</option>
      </select>

      <label>Compute Device</label>
      <select value={device} onChange={(e) => setDevice(e.target.value)}>
        <option value="auto">Auto Detection</option>
        <option value="cpu">CPU</option>
        <option value="mps">Apple Metal (MPS)</option>
      </select>

      <div className="confidence-label">
        <label>Detection Confidence</label>
        <strong>{Math.round(confidence * 100)}%</strong>
      </div>
      <input
        type="range"
        min="0.1"
        max="0.95"
        step="0.05"
        value={confidence}
        onChange={(e) => setConfidence(Number(e.target.value))}
      />

      <div className="toggle-row">
        <div>
          <strong>Object Tracking</strong>
          <span>ByteTrack ID persistence</span>
        </div>
        <button
          className={`toggle ${tracking ? "enabled" : ""}`}
          onClick={() => setTracking(!tracking)}
          aria-label="Toggle object tracking"
        >
          <span />
        </button>
      </div>
    </section>
  );
}

function ChartPanel({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children: React.ReactNode;
}) {
  return (
    <section className="panel chart-panel">
      <PanelHeader kicker={subtitle} title={title} />
      {children}
    </section>
  );
}

function PerformanceChart({
  data,
  dataKey,
  color,
}: {
  data: { time: string; fps: number; latency: number }[];
  dataKey: "fps" | "latency";
  color: string;
}) {
  return (
    <ResponsiveContainer width="100%" height={230}>
      <LineChart data={data}>
        <CartesianGrid stroke="#273348" strokeDasharray="3 3" />
        <XAxis dataKey="time" tick={{ fill: "#9aaac1", fontSize: 10 }} />
        <YAxis tick={{ fill: "#9aaac1", fontSize: 10 }} />
        <Tooltip contentStyle={{ background: "#111d30", border: "1px solid #344662", color: "#fff" }} />
        <Line type="monotone" dataKey={dataKey} stroke={color} strokeWidth={3} dot={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

function HistoryPanel({
  history,
  refresh,
}: {
  history: DetectionHistory[];
  refresh: () => void;
}) {
  return (
    <section className="panel history-panel">
      <PanelHeader kicker="PERSISTENT EVENT STORE" title="Detection History">
        <button className="refresh-button" onClick={() => void refresh()}>
          <RefreshCw size={15} /> Refresh
        </button>
      </PanelHeader>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>EVENT</th>
              <th>TIMESTAMP</th>
              <th>DETECTIONS</th>
              <th>LATENCY</th>
              <th>FPS</th>
              <th>TRACKING</th>
            </tr>
          </thead>
          <tbody>
            {history.slice(0, 12).map((event) => (
              <tr key={event.event_id}>
                <td>#{event.event_id}</td>
                <td>{new Date(event.timestamp).toLocaleString()}</td>
                <td>{event.detection_count}</td>
                <td>{Number(event.inference_latency_ms ?? 0).toFixed(1)} ms</td>
                <td>{Number(event.fps ?? 0).toFixed(1)}</td>
                <td>{event.tracking_enabled ? "Enabled" : "Disabled"}</td>
              </tr>
            ))}
            {history.length === 0 && (
              <tr>
                <td colSpan={6} className="empty-row">
                  No recorded events yet. Start the camera to generate history.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="info-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

export default App;
