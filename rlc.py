"""
Análisis Interactivo de Filtro RLC con Barrido de Frecuencias
=============================================================
Ejecutar con:  streamlit run filtro_rlc_barrido.py

Dependencias:  pip install streamlit plotly scipy numpy
"""

import numpy as np
from scipy import signal
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ─────────────────────────────────────────────
#  CONFIGURACIÓN DE PÁGINA
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Filtro RLC — Barrido de Frecuencias",
    page_icon="⚡",
    layout="wide",
)

# ─────────────────────────────────────────────
#  ESTILOS GLOBALES
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Source+Sans+3:wght@300;400;600&family=JetBrains+Mono:wght@400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'Source Sans 3', sans-serif;
  }
  h1, h2, h3 { font-family: 'Playfair Display', serif; }

  /* Fondo general */
  .stApp { background: #0d1117; color: #e6edf3; }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
  }

  /* Tarjetas de métricas */
  .metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 10px;
    text-align: center;
  }
  .metric-label {
    font-size: 0.78rem;
    color: #8b949e;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 4px;
  }
  .metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.35rem;
    font-weight: 600;
    color: #58a6ff;
  }
  .metric-unit {
    font-size: 0.75rem;
    color: #8b949e;
    margin-left: 4px;
  }

  /* Alerta de criterio */
  .alert-ok {
    background: rgba(63,185,80,0.12);
    border: 1px solid #3fb950;
    border-radius: 8px;
    padding: 12px 16px;
    color: #3fb950;
    font-weight: 600;
  }
  .alert-warn {
    background: rgba(210,153,34,0.12);
    border: 1px solid #d2991f;
    border-radius: 8px;
    padding: 12px 16px;
    color: #e3b341;
    font-weight: 600;
  }
  .alert-bad {
    background: rgba(248,81,73,0.12);
    border: 1px solid #f85149;
    border-radius: 8px;
    padding: 12px 16px;
    color: #ff7b72;
    font-weight: 600;
  }

  /* Título principal */
  .main-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.1rem;
    font-weight: 700;
    background: linear-gradient(90deg, #58a6ff 0%, #79c0ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
  }
  .main-subtitle {
    color: #8b949e;
    font-size: 0.95rem;
    margin-top: 4px;
    margin-bottom: 28px;
  }

  /* Separador */
  .divider {
    border: none;
    border-top: 1px solid #30363d;
    margin: 20px 0;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  FUNCIONES DE CÁLCULO
# ─────────────────────────────────────────────

def calcular_parametros(R, L, C):
    """Parámetros clave del filtro RLC serie (salida en R)."""
    w0 = 1.0 / np.sqrt(L * C)        # frecuencia de resonancia [rad/s]
    BW = R / L                        # ancho de banda [rad/s]
    Q  = w0 / BW                      # factor de calidad
    tau = 2.0 * L / R                 # constante de tiempo [s]
    return w0, BW, Q, tau


def respuesta_teorica(R, L, C, w_vec):
    """
    Respuesta en frecuencia teórica del filtro pasa-banda RLC.
    H(jω) = (R/L·jω) / (−ω² + jω·R/L + 1/LC)
    """
    num = [R / L, 0]          # numerador: (R/L)·s
    den = [1, R / L, 1/(L*C)] # denominador: s² + (R/L)·s + 1/LC
    sys = signal.TransferFunction(num, den)
    _, H = signal.freqs(num, den, worN=w_vec)
    return np.abs(H)


def simular_chirp(R, L, C, w_min, w_max, beta, Fs=1e5):
    """
    Simula la respuesta del filtro RLC a una señal chirp lineal.
    Devuelve (tiempo, x_chirp, y_respuesta, envelope, freq_inst).
    """
    num = [R / L, 0]
    den = [1, R / L, 1/(L*C)]
    sys_tf = signal.TransferFunction(num, den)

    # Duración del barrido: desde w_min hasta w_max
    T_total = (w_max - w_min) / beta          # en segundos
    T_total = max(T_total, 0.05)
    t = np.arange(0, T_total, 1.0 / Fs)

    # Señal chirp
    phi = w_min * t + 0.5 * beta * t**2
    x = np.cos(phi)

    # Respuesta del sistema (lsim)
    _, y, _ = signal.lsim(sys_tf, x, t)

    # Envolvente con transformada de Hilbert
    analytic = signal.hilbert(y)
    envelope = np.abs(analytic)

    # Frecuencia instantánea [rad/s]
    freq_inst = w_min + beta * t

    return t, x, y, envelope, freq_inst


def velocidad_relativa(beta, BW):
    """β / BW² — cuánto del criterio estamos usando."""
    return beta / (BW ** 2)


# ─────────────────────────────────────────────
#  SIDEBAR — CONTROLES
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Parámetros del circuito")
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    st.markdown("**Componentes RLC**")
    R = st.slider("Resistencia R [Ω]",   min_value=1.0,   max_value=500.0, value=50.0,  step=1.0)
    L = st.slider("Inductancia L [mH]",  min_value=0.1,   max_value=100.0, value=10.0,  step=0.1)
    C = st.slider("Capacitancia C [μF]", min_value=0.01,  max_value=100.0, value=10.0,  step=0.01)

    # Convertir a SI
    L_si = L * 1e-3
    C_si = C * 1e-6

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("**Barrido de frecuencias**")

    w0, BW, Q, tau = calcular_parametros(R, L_si, C_si)
    f0 = w0 / (2 * np.pi)

    # Rango de barrido alrededor de la resonancia
    rango_dec = st.slider("Rango (décadas ±)", min_value=0.5, max_value=3.0, value=1.5, step=0.1)
    f_min = f0 / (10 ** rango_dec)
    f_max = f0 * (10 ** rango_dec)
    w_min = 2 * np.pi * f_min
    w_max = 2 * np.pi * f_max

    # Velocidad de barrido en unidades del criterio
    criterio_max = BW ** 2
    beta_factor = st.slider(
        "Velocidad β / BW²",
        min_value=0.01, max_value=5.0, value=0.1, step=0.01,
        help="β/BW² ≪ 1 → barrido correcto | β/BW² ≫ 1 → distorsión severa"
    )
    beta = beta_factor * criterio_max   # velocidad real [rad/s²]

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("**Visualización**")
    mostrar_chirp   = st.checkbox("Mostrar señal Chirp", value=True)
    mostrar_tiempo  = st.checkbox("Mostrar respuesta temporal", value=True)
    escala_dB       = st.checkbox("Escala en dB", value=False)


# ─────────────────────────────────────────────
#  CÁLCULOS PRINCIPALES
# ─────────────────────────────────────────────
w0, BW, Q, tau = calcular_parametros(R, L_si, C_si)
f0 = w0 / (2 * np.pi)
BW_Hz = BW / (2 * np.pi)

# Respuesta teórica (escala logarítmica)
N_pts = 800
w_vec = np.logspace(np.log10(w_min * 0.5), np.log10(w_max * 2), N_pts)
f_vec = w_vec / (2 * np.pi)
H_teo = respuesta_teorica(R, L_si, C_si, w_vec)

# Simulación chirp
t, x_chirp, y_resp, envelope, freq_inst = simular_chirp(
    R, L_si, C_si, w_min, w_max, beta
)
f_inst = freq_inst / (2 * np.pi)


# ─────────────────────────────────────────────
#  CABECERA
# ─────────────────────────────────────────────
st.markdown('<p class="main-title">Filtro RLC — Análisis de Barrido</p>', unsafe_allow_html=True)
st.markdown('<p class="main-subtitle">Respuesta teórica vs. respuesta medida con señal Chirp lineal</p>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  MÉTRICAS
# ─────────────────────────────────────────────
cols = st.columns(5)
metricas = [
    ("Frecuencia de resonancia",  f"{f0:.1f}",      "Hz"),
    ("Factor de calidad Q",       f"{Q:.2f}",        ""),
    ("Ancho de banda BW",         f"{BW_Hz:.2f}",   "Hz"),
    ("Constante de tiempo τ",     f"{tau*1e3:.2f}",  "ms"),
    ("Vel. de barrido β",         f"{beta:.2f}",    "rad/s²"),
]
for col, (label, value, unit) in zip(cols, metricas):
    with col:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}<span class="metric-unit">{unit}</span></div>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  CRITERIO DE BARRIDO
# ─────────────────────────────────────────────
ratio = velocidad_relativa(beta, BW)
if ratio < 0.1:
    clase, icono, texto = "alert-ok",   "✅", f"Barrido correcto — β/BW² = {ratio:.3f} ≪ 1. La respuesta medida coincide con la teórica."
elif ratio < 1.0:
    clase, icono, texto = "alert-warn", "⚠️", f"Barrido moderado — β/BW² = {ratio:.3f}. Puede haber leve distorsión en el pico."
else:
    clase, icono, texto = "alert-bad",  "❌", f"Barrido demasiado rápido — β/BW² = {ratio:.2f} ≫ 1. Distorsión severa: la curva medida no representa al filtro."

st.markdown(f'<div class="{clase}">{icono} {texto}</div>', unsafe_allow_html=True)
st.markdown("")


# ─────────────────────────────────────────────
#  COLORES DEL TEMA
# ─────────────────────────────────────────────
COL_TEO = "#58a6ff"    # azul — teórico
COL_MED = "#ff7b72"    # rojo — medido
COL_CHI = "#d2a679"    # arena — chirp
COL_RES = "#79c0ff"    # celeste — respuesta temporal
COL_ENV = "#ffa657"    # naranja — envolvente
BG      = "#0d1117"
GRID    = "#30363d"
TEXT    = "#8b949e"

LAYOUT_BASE = dict(
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=dict(family="Source Sans 3", color=TEXT),
    margin=dict(l=60, r=30, t=50, b=50),
    legend=dict(
        bgcolor="#161b22", bordercolor=GRID, borderwidth=1,
        font=dict(size=12)
    ),
)

# Estilo base para ejes — se fusiona en cada update_layout
AXIS_BASE = dict(gridcolor=GRID, zerolinecolor=GRID, color=TEXT)


# ─────────────────────────────────────────────
#  GRÁFICO 1: RESPUESTA EN FRECUENCIA
# ─────────────────────────────────────────────
st.markdown("### Respuesta en Frecuencia")

# Procesar envolvente: muestrear en la grilla de frecuencias teórica
#   (solo las frecuencias dentro del rango de barrido)
mask = (f_inst >= f_vec.min()) & (f_inst <= f_vec.max())
f_env_plot = f_inst[mask]
env_plot   = envelope[mask]

# Normalizar por el pico teórico
H_peak = H_teo.max()
H_norm      = H_teo / H_peak
env_norm    = env_plot / H_peak if H_peak > 0 else env_plot

if escala_dB:
    y_teo    = 20 * np.log10(np.maximum(H_norm, 1e-6))
    y_env    = 20 * np.log10(np.maximum(env_norm, 1e-6))
    y_label  = "Magnitud [dB]"
    y_ref    = 0
else:
    y_teo    = H_norm
    y_env    = env_norm
    y_label  = "Magnitud normalizada"
    y_ref    = 1.0

fig1 = go.Figure()

# Respuesta teórica
fig1.add_trace(go.Scatter(
    x=f_vec, y=y_teo,
    mode="lines", name="Teórica",
    line=dict(color=COL_TEO, width=2.5),
))

# Respuesta medida (envolvente del chirp)
fig1.add_trace(go.Scatter(
    x=f_env_plot, y=y_env,
    mode="lines", name="Medida (Chirp)",
    line=dict(color=COL_MED, width=2, dash="dot"),
))

# Marcador de resonancia
fig1.add_vline(
    x=f0, line=dict(color="#3fb950", width=1.2, dash="dash"),
    annotation_text=f"f₀ = {f0:.1f} Hz",
    annotation_font=dict(color="#3fb950", size=11),
    annotation_position="top right",
)

# Marcadores de BW (−3 dB)
f_lo = f0 - BW_Hz / 2
f_hi = f0 + BW_Hz / 2
y_3dB = -3 if escala_dB else 1 / np.sqrt(2)
fig1.add_shape(type="line",
    x0=f_lo, x1=f_hi, y0=y_3dB, y1=y_3dB,
    line=dict(color="#d2a679", width=1.5, dash="dot"),
)
fig1.add_annotation(
    x=f_hi, y=y_3dB, text=" −3 dB",
    showarrow=False, font=dict(color="#d2a679", size=11),
    xanchor="left"
)

fig1.update_layout(
    **LAYOUT_BASE,
    title=dict(text="Respuesta de transferencia  |H(f)|", font=dict(size=15, color="#e6edf3")),
    xaxis=dict(**AXIS_BASE, title="Frecuencia [Hz]", type="log"),
    yaxis=dict(**AXIS_BASE, title=y_label),
    height=420,
)

st.plotly_chart(fig1, use_container_width=True)


# ─────────────────────────────────────────────
#  GRÁFICOS INFERIORES (condicionales)
# ─────────────────────────────────────────────
show_bottom = mostrar_chirp or mostrar_tiempo
if show_bottom:
    if mostrar_chirp and mostrar_tiempo:
        cols_g = st.columns(2)
    else:
        cols_g = [st.container(), None]

    # ── Señal Chirp ──────────────────────────
    if mostrar_chirp:
        ctx = cols_g[0] if mostrar_tiempo else st.container()
        with ctx:
            st.markdown("### Señal Chirp (entrada)")
            # Mostrar solo los primeros 2000 puntos para claridad
            n_show = min(2000, len(t))
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=t[:n_show] * 1e3,
                y=x_chirp[:n_show],
                mode="lines", name="x(t)",
                line=dict(color=COL_CHI, width=1.2),
            ))
            fig2.update_layout(
                **LAYOUT_BASE,
                title=dict(text="Chirp: x(t) = cos(ω_min·t + β·t²/2)", font=dict(size=14, color="#e6edf3")),
                xaxis=dict(**AXIS_BASE, title="Tiempo [ms]"),
                yaxis=dict(**AXIS_BASE, title="Amplitud"),
                height=340,
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── Respuesta temporal ───────────────────
    if mostrar_tiempo:
        ctx = cols_g[1] if mostrar_chirp else st.container()
        with ctx:
            st.markdown("### Respuesta del filtro (salida)")
            n_show = min(2000, len(t))
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=t[:n_show] * 1e3,
                y=y_resp[:n_show],
                mode="lines", name="y(t)",
                line=dict(color=COL_RES, width=1.2),
            ))
            fig3.add_trace(go.Scatter(
                x=t[:n_show] * 1e3,
                y=envelope[:n_show],
                mode="lines", name="Envolvente",
                line=dict(color=COL_ENV, width=2, dash="dash"),
            ))
            fig3.add_trace(go.Scatter(
                x=t[:n_show] * 1e3,
                y=-envelope[:n_show],
                mode="lines", showlegend=False,
                line=dict(color=COL_ENV, width=2, dash="dash"),
            ))
            fig3.update_layout(
                **LAYOUT_BASE,
                title=dict(text="y(t) — Respuesta temporal y envolvente", font=dict(size=14, color="#e6edf3")),
                xaxis=dict(**AXIS_BASE, title="Tiempo [ms]"),
                yaxis=dict(**AXIS_BASE, title="Amplitud"),
                height=340,
            )
            st.plotly_chart(fig3, use_container_width=True)


# ─────────────────────────────────────────────
#  TABLA DE CRITERIO
# ─────────────────────────────────────────────
st.markdown("### Criterio de velocidad de barrido")
st.markdown(f"""
| Parámetro | Valor |
|-----------|-------|
| Ancho de banda BW = R/L | **{BW:.2f} rad/s** = {BW_Hz:.2f} Hz |
| Criterio máximo β_max = BW² | **{criterio_max:.2f} rad²/s²** |
| Velocidad actual β | **{beta:.2f} rad²/s²** |
| Relación β / BW² | **{ratio:.3f}** {"✅ < 0.1" if ratio < 0.1 else ("⚠️ 0.1–1" if ratio < 1 else "❌ > 1")} |
| Constante de tiempo τ = 2L/R | **{tau*1e3:.2f} ms** |
| Duración del barrido | **{(w_max - w_min) / beta * 1e3:.1f} ms** |
""")


# ─────────────────────────────────────────────
#  PIE DE PÁGINA
# ─────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown(
    '<p style="color:#484f58; font-size:0.8rem; text-align:center;">'
    'Filtro RLC serie — salida en R (pasa-banda) · '
    'H(s) = (R/L)·s / (s² + (R/L)·s + 1/LC) · '
    'Simulación con scipy.signal'
    '</p>',
    unsafe_allow_html=True
)