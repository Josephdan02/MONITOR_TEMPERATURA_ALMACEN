/* Tablero HTML del Monitor Inteligente de Temperatura.
 * Consume /api/estado y /api/historial del servidor local Python.
 * El grafico se dibuja con canvas nativo (sin dependencias externas).
 */
"use strict";

const COLORES_ZONA = {
  recepcion: "#00c8ff",
  almacenamiento: "#ffc800",
  despacho: "#c864ff",
};
const NOMBRE_ZONA = {
  recepcion: "Recepcion",
  almacenamiento: "Almacenamiento",
  despacho: "Despacho",
};

let historialCache = [];
let modeloInfo = null;

const $ = (id) => document.getElementById(id);

function fmtFechaHora(f, h) {
  if (!f) return "-";
  return h ? `${f} ${h}` : f;
}

async function fetchJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}

/* ---------------- Tarjetas de zona ---------------- */
function renderZonas(zonas) {
  const cont = $("zonas");
  cont.innerHTML = "";
  for (const [id, z] of Object.entries(zonas)) {
    const temp = z.temperatura;
    const estadoTxt = temp === undefined ? "SIN_DATOS" : (z.estado_regla || "NORMAL");
    const clase = temp === undefined ? "sin-datos"
      : estadoTxt === "ALERTA" ? "alerta" : "normal";
    const discrepancia = z.coincidencia === false;
    const card = document.createElement("div");
    card.className = "tarjeta-zona " + clase + (discrepancia ? " discrepancia" : "");
    card.innerHTML = `
      <h3>${z.nombre || NOMBRE_ZONA[id] || id}</h3>
      <div class="temp">${temp !== undefined ? temp.toFixed(1) : "--"}<small> C</small></div>
      <span class="estado ${estadoTxt}">${estadoTxt}</span>
      <div class="detalle">
        Fecha: ${fmtFechaHora(z.fecha, z.hora)}<br>
        P(alerta) modelo: ${z.probabilidad !== undefined ? Number(z.probabilidad).toFixed(4) : "-"}<br>
        Regla: ${z.estado_regla || "-"} &middot; Modelo: ${z.estado_modelo || "-"}
      </div>
      ${discrepancia ? '<div class="discrepancia-aviso">Discrepancia regla/modelo</div>' : ""}
    `;
    cont.appendChild(card);
  }
}

/* ---------------- Resumen ---------------- */
function renderResumen(res) {
  $("totalLecturas").textContent = res.total_lecturas ?? "-";
  $("totalAlertas").textContent = res.total_alertas ?? "-";
  $("totalDiscrepancias").textContent = res.total_discrepancias ?? "-";
  $("ultimaActualizacion").textContent = res.ultima_actualizacion ?? "-";
  const g = $("estadoGlobal");
  g.textContent = "Sistema activo";
  g.classList.add("activo");
}

/* ---------------- Grafico de lineas (canvas nativo) ---------------- */
function dibujarGrafico() {
  const canvas = $("grafico");
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 800;
  const h = 260;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  // Fondo
  ctx.fillStyle = "#0d1117";
  ctx.fillRect(0, 0, w, h);

  if (!historialCache.length) {
    ctx.fillStyle = "#8b949e";
    ctx.font = "14px Segoe UI";
    ctx.fillText("Sin datos todavia. Esperando lecturas...", 20, h / 2);
    return;
  }

  // Tomar las ultimas 120 lecturas para legibilidad.
  const datos = historialCache.slice(-120);
  const temps = datos.map((d) => parseFloat(d.temperatura));
  const minT = Math.min(10, ...temps) - 1;
  const maxT = Math.max(40, ...temps) + 1;
  const n = datos.length;

  const padL = 40, padR = 10, padT = 12, padB = 28;
  const iw = w - padL - padR, ih = h - padT - padB;
  const x = (i) => padL + (i / Math.max(n - 1, 1)) * iw;
  const y = (t) => padT + ih - ((t - minT) / (maxT - minT)) * ih;

  // Grid y etiquetas de eje Y
  ctx.strokeStyle = "#21262d";
  ctx.fillStyle = "#8b949e";
  ctx.font = "10px Segoe UI";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const t = minT + ((maxT - minT) * i) / 4;
    const yy = y(t);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
    ctx.fillText(t.toFixed(0) + " C", 6, yy + 3);
  }

  // Linea de umbral 25 C
  const yUmbral = y(25);
  ctx.strokeStyle = "#d29922";
  ctx.setLineDash([6, 4]);
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(padL, yUmbral); ctx.lineTo(w - padR, yUmbral); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#d29922";
  ctx.fillText("25.0", w - padR - 30, yUmbral - 5);

  // Una serie por zona
  const porZona = {};
  datos.forEach((d, i) => {
    (porZona[d.zona] = porZona[d.zona] || []).push({ i, t: parseFloat(d.temperatura) });
  });
  for (const [zona, pts] of Object.entries(porZona)) {
    ctx.strokeStyle = COLORES_ZONA[zona] || "#fff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const px = x(p.i), py = y(p.t);
      idx === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    });
    ctx.stroke();
    // puntos de alerta
    pts.forEach((p) => {
      if (p.t >= 25) {
        ctx.fillStyle = COLORES_ZONA[zona] || "#fff";
        ctx.beginPath();
        ctx.arc(x(p.i), y(p.t), 3, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }
}

/* ---------------- Tabla de historial ---------------- */
function coincideTexto(v) {
  if (v === true || v === "True") return '<span class="chip NORMAL">SI</span>';
  if (v === false || v === "False") return '<span class="chip DIF">NO</span>';
  return "-";
}

function renderTabla() {
  const zona = $("filtroZona").value;
  const estado = $("filtroEstado").value;
  const soloAlertas = $("filtroAlertas").checked;
  const soloDesc = $("filtroDiscrepancias").checked;

  let filas = historialCache.slice().reverse(); // mas reciente primero
  if (zona) filas = filas.filter((f) => f.zona === zona);
  if (estado) filas = filas.filter((f) => f.estado_regla === estado);
  if (soloAlertas) filas = filas.filter((f) => f.estado_regla === "ALERTA");
  if (soloDesc) filas = filas.filter((f) => String(f.coincidencia) === "False");
  filas = filas.slice(0, 300);

  const tbody = document.querySelector("#tablaHistorial tbody");
  tbody.innerHTML = filas.map((f) => `
    <tr>
      <td>${f.id}</td>
      <td>${NOMBRE_ZONA[f.zona] || f.zona}</td>
      <td>${f.temperatura}</td>
      <td>${f.fecha}</td>
      <td>${f.hora}</td>
      <td>${Number(f.probabilidad).toFixed(4)}</td>
      <td><span class="chip ${f.estado_regla}">${f.estado_regla}</span></td>
      <td><span class="chip ${f.estado_modelo}">${f.estado_modelo}</span></td>
      <td>${coincideTexto(f.coincidencia)}</td>
    </tr>`).join("");
}

/* ---------------- Exportar CSV ---------------- */
$("btnExportar").addEventListener("click", () => {
  if (!historialCache.length) { alert("No hay datos para exportar."); return; }
  const cols = ["id","zona","temperatura","fecha","hora","probabilidad",
                "estado_regla","estado_modelo","coincidencia"];
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const csv = [cols.join(",")]
    .concat(historialCache.map((f) => cols.map((c) => esc(f[c])).join(",")))
    .join("\n");
  const blob = new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "historial_temperatura.csv";
  a.click();
  URL.revokeObjectURL(a.href);
});

["filtroZona", "filtroEstado", "filtroAlertas", "filtroDiscrepancias"]
  .forEach((id) => $(id).addEventListener("change", renderTabla));

/* ---------------- TinyML ---------------- */
function renderTinyML(info) {
  if (!info) return;
  const kb = (b) => (b / 1024).toFixed(1) + " KB";
  const dif = info.tamano_keras && info.tamano_tflite
    ? ((1 - info.tamano_tflite / info.tamano_keras) * 100).toFixed(1) + "% menor"
    : "-";
  $("tinymlDatos").innerHTML = `
    <div class="dato"><b>${kb(info.tamano_keras)}</b>modelo.keras</div>
    <div class="dato"><b>${kb(info.tamano_tflite)}</b>modelo.tflite</div>
    <div class="dato"><b>${dif}</b>reduccion TFLite vs Keras</div>
    <div class="dato"><b>${info.entrada_shape ? JSON.stringify(info.entrada_shape) : "-"}</b>entrada (shape)</div>
    <div class="dato"><b>${info.entrada_dtype || "-"}</b>tipo de entrada</div>
    <div class="dato"><b>float32 [0,1]</b>normalizacion (T-10)/30</div>`;
}

/* ---------------- Ciclo de actualizacion ---------------- */
async function actualizar() {
  try {
    const estado = await fetchJSON("/api/estado");
    renderZonas(estado.zonas || {});
    renderResumen(estado.resumen || {});
    const hist = await fetchJSON("/api/historial");
    historialCache = hist;
    renderTabla();
    dibujarGrafico();
  } catch (e) {
    const g = $("estadoGlobal");
    g.textContent = "Sin conexion al servidor local";
    g.classList.remove("activo");
  }
}

// Cargar info del modelo desde estado.json si esta disponible.
async function cargarModeloInfo() {
  try {
    const r = await fetch("/api/modelo", { cache: "no-store" });
    if (r.ok) { modeloInfo = await r.json(); renderTinyML(modeloInfo); }
  } catch (e) { /* opcional */ }
}

actualizar();
cargarModeloInfo();
setInterval(actualizar, 2000);
window.addEventListener("resize", dibujarGrafico);
