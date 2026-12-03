"use strict";

(function () {
  const el = (id) => document.getElementById(id);

  async function apiRequest(path, options = {}) {
    try {
      const res = await fetch(path, {
        headers: { "Content-Type": "application/json" },
        ...options,
      });
      const payload = await res.json().catch(() => null);
      if (!res.ok) {
        return {
          success: false,
          data: null,
          error: (payload && payload.error) || `HTTP ${res.status}`,
        };
      }
      return payload || { success: false, data: null, error: "Resposta inválida do servidor" };
    } catch (err) {
      // Falha de rede/servidor: os chamadores tratam como um envelope de erro,
      // em vez de deixar uma promise rejeitada sem tratamento.
      return { success: false, data: null, error: String(err) };
    }
  }

  async function patchConfig(patch) {
    const result = await apiRequest("/api/config", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
    if (result.success && result.data) {
      syncControlsFromConfig(result.data);
      await refreshTelemetryAndEvents();
    } else {
      const cfgRes = await apiRequest("/api/config");
      if (cfgRes.success && cfgRes.data) {
        syncControlsFromConfig(cfgRes.data);
      }
    }
    return result;
  }

  function syncControlsFromConfig(cfg) {
    el("ctrl-source").value = cfg.source;
    el("ctrl-camera-index").value = cfg.camera_index;
    if (el("ctrl-record")) {
      el("ctrl-record").checked = Boolean(cfg.record_events);
    }
    if (el("ctrl-mirror")) {
      el("ctrl-mirror").checked = Boolean(cfg.mirror);
    }
    el("ctrl-scenario").value = cfg.simulator.scenario;
    el("ctrl-width").value = cfg.width;
    el("ctrl-height").value = cfg.height;

    const presetKey = `${cfg.width}x${cfg.height}`;
    const presetSelect = el("ctrl-res-preset");
    if ([...presetSelect.options].some((o) => o.value === presetKey)) {
      presetSelect.value = presetKey;
    }

    el("ctrl-fps").value = cfg.target_fps;
    el("lbl-fps").textContent = `${cfg.target_fps} FPS`;
    el("kpi-resolution").textContent = `${cfg.width} x ${cfg.height}`;
    el("stream-res-label").textContent = `${cfg.width}x${cfg.height} @ ${cfg.target_fps} FPS`;
    document.querySelectorAll(".chip[data-fps]").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.fps) === cfg.target_fps);
    });

    el("ctrl-sim-speed").value = cfg.simulator.speed_multiplier;
    el("lbl-sim-speed").textContent = `${cfg.simulator.speed_multiplier.toFixed(1)}x`;

    el("ctrl-palette").value = cfg.thermal.palette;
    el("ctrl-temp-min").value = cfg.thermal.min_temp_c;
    el("ctrl-temp-max").value = cfg.thermal.max_temp_c;
    el("ctrl-temp-alarm").value = cfg.thermal.overheat_threshold_c;
    el("ctrl-kinetic-heat").value = cfg.thermal.kinetic_heat_gain;
    el("lbl-kinetic").textContent = `${Math.round(cfg.thermal.kinetic_heat_gain * 100)}%`;
    el("ctrl-show-hotspots").checked = cfg.thermal.show_hotspots;
    el("ctrl-show-isotherms").checked = cfg.thermal.show_isotherms;
    el("ctrl-show-scale").checked = cfg.thermal.show_scale_bar;

    el("ctrl-algorithm").value = cfg.motion.algorithm;
    el("ctrl-sensitivity").value = cfg.motion.sensitivity;
    el("lbl-sensitivity").textContent = `${cfg.motion.sensitivity}%`;
    el("ctrl-min-area").value = cfg.motion.min_area;
    el("ctrl-alarm-pct").value = cfg.motion.alarm_motion_pct;
    el("ctrl-motion-boxes").checked = cfg.motion.show_boxes;
    el("ctrl-motion-trails").checked = cfg.motion.show_trails;
    el("ctrl-roi-enabled").checked = cfg.roi.enabled;

    document.querySelectorAll(".mode-tab").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.mode === cfg.vision_mode);
    });
  }

  function renderTelemetry(tel) {
    el("stream-res-label").textContent = `${tel.width}x${tel.height} @ ${tel.actual_fps.toFixed(1)} FPS`;
    let fpsText = `${tel.actual_fps.toFixed(1)} / ${tel.target_fps} FPS`;
    if (tel.camera_fps > 0) fpsText += ` (câmera ${tel.camera_fps.toFixed(0)})`;
    if (tel.recording) fpsText += " ● REC";
    el("kpi-fps").textContent = fpsText;
    el("kpi-latency").textContent = `Processamento: ${tel.processing_ms.toFixed(1)} ms`;
    el("kpi-motion").textContent = `${tel.motion_percentage.toFixed(1)}%`;
    el("kpi-objects").textContent = `${tel.object_count} objeto(s) em movimento`;
    el("kpi-temp-max").textContent = `${tel.max_temp_c.toFixed(1)} °C`;
    el("kpi-temp-range").textContent = `Mín: ${tel.min_temp_c.toFixed(1)}°C | Méd: ${tel.avg_temp_c.toFixed(1)}°C`;
    el("kpi-resolution").textContent = `${tel.width} x ${tel.height}`;
    el("kpi-coords").textContent = `Hotspot: (${tel.hotspot_x}, ${tel.hotspot_y})`;

    const srcBadge = el("badge-source");
    if (tel.hardware_fallback) {
      srcBadge.textContent = "FONTE: FALLBACK (SEM CÂMERA)";
    } else {
      srcBadge.textContent = tel.source_active === "camera" ? "FONTE: CÂMERA PESSOAL" : "FONTE: MODO TESTE";
    }

    const alertBadge = el("badge-alert");
    alertBadge.textContent = `STATUS: ${tel.alert_level}`;
    alertBadge.className = "badge " + (
      tel.alert_level === "CRITICO"
        ? "badge-critical"
        : tel.alert_level === "ATENCAO"
        ? "badge-warn"
        : "badge-normal"
    );
  }

  const SEVERITY_CLASSES = ["NORMAL", "ATENCAO", "CRITICO"];
  const POLL_INTERVAL_MS = 1000;
  const RECORDINGS_POLL_INTERVAL_MS = 5000;
  let lastEventsSignature = null;
  let lastRecordingsSignature = null;

  function buildEventRow(ev) {
    const row = document.createElement("div");
    row.className = "event-item";
    if (SEVERITY_CLASSES.includes(ev.severity)) {
      row.classList.add(ev.severity);
    }
    const body = document.createElement("span");
    const category = document.createElement("strong");
    category.textContent = `[${ev.category}]`;
    body.append(category, ` ${ev.message}`);
    const time = document.createElement("span");
    time.className = "event-time";
    time.textContent = new Date(ev.timestamp_iso).toLocaleTimeString("pt-BR");
    row.append(body, time);
    return row;
  }

  function renderEvents(items) {
    const visible = (items || []).slice(0, 15);
    const signature = visible.map((ev) => ev.id).join(",");
    if (signature === lastEventsSignature) {
      return;
    }
    lastEventsSignature = signature;
    const container = el("events-list");
    if (visible.length === 0) {
      const empty = document.createElement("div");
      empty.className = "event-item";
      empty.append(Object.assign(document.createElement("span"), {
        textContent: "Nenhum evento registrado.",
      }));
      container.replaceChildren(empty);
      return;
    }
    container.replaceChildren(...visible.map(buildEventRow));
  }

  function formatBytes(total) {
    if (!Number.isFinite(total) || total < 0) return "—";
    if (total < 1024) return `${total} B`;
    const units = ["KB", "MB", "GB", "TB"];
    let value = total / 1024;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
      value /= 1024;
      unit += 1;
    }
    return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[unit]}`;
  }

  function recordingUrl(path, download = false) {
    const encoded = String(path).split("/").map(encodeURIComponent).join("/");
    return `/api/recordings/${encoded}${download ? "?download=true" : ""}`;
  }

  function recordingEmptyHint(message) {
    const empty = document.createElement("div");
    empty.className = "recording-item recording-empty";
    const text = document.createElement("span");
    text.textContent = message;
    empty.append(text);
    return empty;
  }

  function buildRecordingRow(rec) {
    const row = document.createElement("div");
    row.className = "recording-item";

    const info = document.createElement("div");
    info.className = "recording-info";
    const name = document.createElement("strong");
    name.textContent = rec.name;
    name.title = rec.path;
    const meta = document.createElement("span");
    meta.className = "recording-meta-text";
    const moment = new Date(rec.modified_iso);
    const when = Number.isNaN(moment.getTime())
      ? rec.modified_iso
      : moment.toLocaleString("pt-BR");
    meta.textContent = `${when} • ${formatBytes(rec.size_bytes)}`;
    info.append(name, meta);

    const actions = document.createElement("div");
    actions.className = "recording-actions";

    const openLink = document.createElement("a");
    openLink.className = "btn btn-sm btn-secondary";
    openLink.textContent = "Abrir";
    openLink.href = recordingUrl(rec.path);
    openLink.target = "_blank";
    openLink.rel = "noopener";
    actions.append(openLink);

    const download = document.createElement("a");
    download.className = "btn btn-sm btn-secondary";
    download.textContent = "Baixar";
    download.href = recordingUrl(rec.path, true);
    download.setAttribute("download", rec.name);
    actions.append(download);

    if (rec.timings_path) {
      const timings = document.createElement("a");
      timings.className = "btn btn-sm btn-secondary";
      timings.textContent = "Tempos CSV";
      timings.href = recordingUrl(rec.timings_path, true);
      timings.setAttribute("download", "");
      actions.append(timings);
    }

    row.append(info, actions);
    return row;
  }

  function renderRecordings(payload) {
    const container = el("recordings-list");
    if (!container) return;
    const items = (payload && payload.items) || [];
    if (!payload || !payload.available) {
      if (lastRecordingsSignature === "unavailable") return;
      lastRecordingsSignature = "unavailable";
      container.replaceChildren(
        recordingEmptyHint(
          "Galeria indisponível: inicie o servidor com uma pasta de gravações."
        )
      );
      return;
    }
    if (items.length === 0) {
      const signature = `empty:${Boolean(payload.recording_enabled)}`;
      if (lastRecordingsSignature === signature) return;
      lastRecordingsSignature = signature;
      container.replaceChildren(
        recordingEmptyHint(
          payload.recording_enabled
            ? "Nenhuma gravação encontrada ainda."
            : "Ative 'Gravar Vídeo dos Movimentos' e use a câmera física para gravar eventos."
        )
      );
      return;
    }
    const signature = items
      .map((rec) => `${rec.path}:${rec.size_bytes}:${rec.modified_iso}`)
      .join(",");
    if (signature === lastRecordingsSignature) return;
    lastRecordingsSignature = signature;
    container.replaceChildren(...items.map(buildRecordingRow));
  }

  async function refreshRecordings() {
    const res = await apiRequest("/api/recordings?limit=30");
    if (res.success) {
      renderRecordings(res.data);
    }
  }

  function bindEvents() {
    document.querySelectorAll(".mode-tab").forEach((tab) => {
      tab.addEventListener("click", () => patchConfig({ vision_mode: tab.dataset.mode }));
    });

    document.querySelectorAll("[data-anomaly]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await apiRequest("/api/anomaly", {
          method: "POST",
          body: JSON.stringify({ kind: btn.dataset.anomaly, duration_frames: 50 }),
        });
        refreshTelemetryAndEvents();
      });
    });

    document.querySelectorAll("[data-thermal-profile]").forEach((btn) => {
      btn.addEventListener("click", () =>
        patchConfig({ thermal_profile: btn.dataset.thermalProfile })
      );
    });

    if (el("btn-reconnect-cam")) {
      el("btn-reconnect-cam").addEventListener("click", async () => {
        await apiRequest("/api/camera/reconnect", { method: "POST" });
        const cfgRes = await apiRequest("/api/config");
        if (cfgRes.success && cfgRes.data) {
          syncControlsFromConfig(cfgRes.data);
        }
        refreshTelemetryAndEvents();
      });
    }

    if (el("ctrl-record")) {
      el("ctrl-record").addEventListener("change", async (e) => {
        await patchConfig({ record_events: e.target.checked });
        refreshRecordings();
      });
    }
    if (el("ctrl-mirror")) {
      el("ctrl-mirror").addEventListener("change", (e) =>
        patchConfig({ mirror: e.target.checked })
      );
    }

    el("btn-recalibrate").addEventListener("click", async () => {
      await apiRequest("/api/reset", { method: "POST" });
      refreshTelemetryAndEvents();
    });

    el("btn-clear-events").addEventListener("click", async () => {
      await apiRequest("/api/events", { method: "DELETE" });
      refreshTelemetryAndEvents();
    });

    if (el("btn-refresh-recordings")) {
      el("btn-refresh-recordings").addEventListener("click", refreshRecordings);
    }

    el("ctrl-source").addEventListener("change", (e) => patchConfig({ source: e.target.value }));
    el("ctrl-camera-index").addEventListener("change", (e) =>
      patchConfig({ camera_index: Number(e.target.value) })
    );
    el("ctrl-scenario").addEventListener("change", (e) =>
      patchConfig({ simulator: { scenario: e.target.value } })
    );

    el("ctrl-res-preset").addEventListener("change", (e) =>
      patchConfig({ resolution_preset: e.target.value })
    );
    el("ctrl-width").addEventListener("change", (e) =>
      patchConfig({ width: Number(e.target.value), height: Number(el("ctrl-height").value) })
    );
    el("ctrl-height").addEventListener("change", (e) =>
      patchConfig({ width: Number(el("ctrl-width").value), height: Number(e.target.value) })
    );

    el("ctrl-fps").addEventListener("input", (e) => {
      el("lbl-fps").textContent = `${e.target.value} FPS`;
    });
    el("ctrl-fps").addEventListener("change", (e) =>
      patchConfig({ target_fps: Number(e.target.value) })
    );

    document.querySelectorAll(".chip[data-fps]").forEach((chip) => {
      chip.addEventListener("click", () => patchConfig({ target_fps: Number(chip.dataset.fps) }));
    });

    el("ctrl-sim-speed").addEventListener("input", (e) => {
      el("lbl-sim-speed").textContent = `${Number(e.target.value).toFixed(1)}x`;
    });
    el("ctrl-sim-speed").addEventListener("change", (e) =>
      patchConfig({ simulator: { speed_multiplier: Number(e.target.value) } })
    );

    el("ctrl-palette").addEventListener("change", (e) =>
      patchConfig({ thermal: { palette: e.target.value } })
    );
    const updateTempScale = (e) => {
      const minC = Number(el("ctrl-temp-min").value);
      const maxC = Number(el("ctrl-temp-max").value);
      let alarmC = Number(el("ctrl-temp-alarm").value);
      if (
        e &&
        e.target &&
        e.target.id !== "ctrl-temp-alarm" &&
        minC < maxC
      ) {
        alarmC = Math.min(maxC, Math.max(minC, alarmC));
        el("ctrl-temp-alarm").value = String(alarmC);
      }
      return patchConfig({
        thermal: {
          min_temp_c: minC,
          max_temp_c: maxC,
          overheat_threshold_c: alarmC,
        },
      });
    };
    el("ctrl-temp-min").addEventListener("change", updateTempScale);
    el("ctrl-temp-max").addEventListener("change", updateTempScale);
    el("ctrl-temp-alarm").addEventListener("change", updateTempScale);

    el("ctrl-kinetic-heat").addEventListener("input", (e) => {
      el("lbl-kinetic").textContent = `${Math.round(Number(e.target.value) * 100)}%`;
    });
    el("ctrl-kinetic-heat").addEventListener("change", (e) =>
      patchConfig({ thermal: { kinetic_heat_gain: Number(e.target.value) } })
    );

    el("ctrl-show-hotspots").addEventListener("change", (e) =>
      patchConfig({ thermal: { show_hotspots: e.target.checked } })
    );
    el("ctrl-show-isotherms").addEventListener("change", (e) =>
      patchConfig({ thermal: { show_isotherms: e.target.checked } })
    );
    el("ctrl-show-scale").addEventListener("change", (e) =>
      patchConfig({ thermal: { show_scale_bar: e.target.checked } })
    );

    el("ctrl-algorithm").addEventListener("change", (e) =>
      patchConfig({ motion: { algorithm: e.target.value } })
    );
    el("ctrl-sensitivity").addEventListener("input", (e) => {
      el("lbl-sensitivity").textContent = `${e.target.value}%`;
    });
    el("ctrl-sensitivity").addEventListener("change", (e) =>
      patchConfig({ motion: { sensitivity: Number(e.target.value) } })
    );
    el("ctrl-min-area").addEventListener("change", (e) =>
      patchConfig({ motion: { min_area: Number(e.target.value) } })
    );
    el("ctrl-alarm-pct").addEventListener("change", (e) =>
      patchConfig({ motion: { alarm_motion_pct: Number(e.target.value) } })
    );
    el("ctrl-motion-boxes").addEventListener("change", (e) =>
      patchConfig({ motion: { show_boxes: e.target.checked } })
    );
    el("ctrl-motion-trails").addEventListener("change", (e) =>
      patchConfig({ motion: { show_trails: e.target.checked } })
    );
    el("ctrl-roi-enabled").addEventListener("change", (e) =>
      patchConfig({ roi: { enabled: e.target.checked } })
    );
  }

  async function refreshTelemetryAndEvents() {
    try {
      const telRes = await apiRequest("/api/telemetry");
      if (telRes.success && telRes.data) {
        renderTelemetry(telRes.data);
      }
      const evRes = await apiRequest("/api/events?limit=15");
      if (evRes.success && evRes.data) {
        renderEvents(evRes.data.items);
      }
    } catch (_err) {
      // Silencia falha transitória de polling
    }
  }

  async function init() {
    bindEvents();
    const cfgRes = await apiRequest("/api/config");
    if (cfgRes.success && cfgRes.data) {
      try {
        syncControlsFromConfig(cfgRes.data);
      } catch (_err) {
        // Controle ausente no HTML não deve impedir o restante do painel.
      }
    }
    await refreshTelemetryAndEvents();
    await refreshRecordings();
    setInterval(() => {
      // Aba em segundo plano não precisa consultar o servidor.
      if (!document.hidden) {
        refreshTelemetryAndEvents();
      }
    }, POLL_INTERVAL_MS);
    setInterval(() => {
      if (!document.hidden) {
        refreshRecordings();
      }
    }, RECORDINGS_POLL_INTERVAL_MS);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
