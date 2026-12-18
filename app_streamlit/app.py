"""
app.py — Asistente virtual de reglamentos UNALM (RAG + Agente)
Ciencia de Datos II — Proyecto Final

Ejecutar localmente:   streamlit run app_streamlit/app.py
En Streamlit Cloud:    archivo principal: app_streamlit/app.py
Clave API:             variable de entorno o secret GEMINI_API_KEY
"""

import streamlit as st

import rag_core as rc

st.set_page_config(page_title="Asistente de Reglamentos UNALM",
                   page_icon="🎓", layout="wide")

# ---------------------------------------------------------------------------
# Barra lateral: configuración
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🎓 Asistente UNALM")
    st.caption("Consulta de reglamentos con RAG + Agente (Ciencia de Datos II)")

    api_key = st.text_input("Clave API de Gemini", type="password",
                            value=st.secrets.get("GEMINI_API_KEY", ""),
                            help="En Streamlit Cloud se configura en Settings → Secrets.")
    k = st.slider("Fragmentos a recuperar (Top-k)", 1, 10, 5)
    umbral = st.slider("Umbral de distancia coseno", 0.20, 0.80, rc.UMBRAL_DISTANCIA, 0.01,
                       help="Menor = más estricto. Si el mejor fragmento supera el umbral, "
                            "el sistema declara falta de evidencia.")
    st.divider()
    st.markdown("**Corpus indexado:** 5 reglamentos UNALM · 425 fragmentos")
    st.markdown("- Reglamento de Estudiantes (0292-2016-CU)")
    st.markdown("- Reglamento de Grados y Títulos (0339-2022-CU)")
    st.markdown("- Reglamento de Prácticas Preprofesionales (0211-2022-CU)")
    st.markdown("- Reglamento de Tesis (0398-2025-CU)")
    st.markdown("- Reglamento de Revalidación (0340-2022-CU)")


@st.cache_resource(show_spinner="Cargando modelo de embeddings y base vectorial…")
def inicializar():
    rc.cargar_modelo_embeddings()
    return rc.cargar_coleccion()


try:
    coleccion = inicializar()
    st.sidebar.success(f"Base vectorial lista: {coleccion.count()} fragmentos")
except Exception as e:  # noqa: BLE001
    st.error(f"No se pudo cargar la base vectorial: {e}")
    st.stop()


def mostrar_fragmentos(fragmentos):
    st.markdown("**Fragmentos recuperados (fuentes):**")
    for i, f in enumerate(fragmentos, 1):
        m = f["metadatos"]
        titulo = (f"#{i} · {m.get('documento', '?')} · Art. {m.get('articulo', '?')} · "
                  f"Pág. {m.get('pagina', m.get('pagina_inicio', '?'))} · "
                  f"distancia {f['distancia']:.3f}")
        with st.expander(titulo):
            st.write(f["texto"])


# ---------------------------------------------------------------------------
# Pestañas principales
# ---------------------------------------------------------------------------

tab_rag, tab_agente, tab_subir = st.tabs(
    ["💬 Consulta a reglamentos", "🤖 Agente con herramientas", "📤 Subir documentos"])

# ...........................................................................
with tab_rag:
    st.subheader("Pregunta sobre los reglamentos de la UNALM")
    pregunta = st.text_input(
        "Escribe tu pregunta",
        placeholder="Ej.: ¿Cuántos créditos necesito para realizar prácticas preprofesionales?")
    if st.button("Consultar", type="primary", key="btn_rag"):
        if not pregunta.strip():
            st.warning("Escribe una pregunta antes de consultar.")
        else:
            with st.spinner("Recuperando fragmentos y generando respuesta…"):
                salida = rc.consultar_reglamento(pregunta, k=k, api_key=api_key,
                                                 umbral=umbral)
            if salida.get("respuesta"):
                # Incluye tanto la respuesta generada como el caso "sin evidencia",
                # donde consultar_reglamento devuelve MSG_SIN_EVIDENCIA como respuesta
                if salida["respuesta"] == rc.MSG_SIN_EVIDENCIA:
                    st.info(salida["respuesta"])
                else:
                    st.markdown("### Respuesta")
                    st.markdown(salida["respuesta"])
                    st.caption(f"Tiempo de generación: {salida['tiempo']} s")
            elif salida.get("aviso"):
                # Hubo evidencia pero falló el LLM: modo degradado con fragmentos
                st.warning(salida["aviso"])
            mostrar_fragmentos(salida["fragmentos"])

# ...........................................................................
with tab_agente:
    st.subheader("Agente inteligente")
    st.markdown(
        "El agente analiza tu solicitud y elige la herramienta adecuada:\n"
        "- `consultar_reglamento()` — preguntas sobre el corpus (RAG)\n"
        "- `generar_pdf_reporte()` — crea un PDF descargable con la respuesta\n"
        "- `buscar_web()` — información externa no incluida en los reglamentos")

    solicitud = st.text_input(
        "¿Qué necesitas?",
        placeholder="Ej.: Genera un PDF con los requisitos para el grado de Bachiller",
        key="txt_agente")
    if st.button("Ejecutar agente", type="primary", key="btn_agente"):
        if not solicitud.strip():
            st.warning("Escribe una solicitud antes de ejecutar el agente.")
        else:
            agente = rc.Agente(api_key=api_key, k=k, umbral=umbral)
            with st.spinner("El agente está trabajando…"):
                reg = agente.ejecutar(solicitud)

            st.markdown("### Trazabilidad del agente")
            c1, c2 = st.columns(2)
            c1.metric("Herramienta seleccionada", reg["herramienta"] or "Ninguna")
            c2.metric("Resultado", "✅ Éxito" if reg["exito"] else "⚠️ No ejecutada / fallo")
            st.caption(f"Motivo de la selección: {reg['motivo']}")
            st.json({"entrada": reg["entrada"], "tiempo_total_s": reg["tiempo_total"]},
                    expanded=False)

            if reg["herramienta"] is None:
                st.info("Esta solicitud no corresponde a ninguna herramienta del agente. "
                        "Prueba con una pregunta sobre reglamentos, pide un PDF o una "
                        "búsqueda web.")
            elif reg["herramienta"] == "consultar_reglamento":
                res = reg["resultado"]
                if res.get("respuesta"):
                    st.markdown("### Respuesta")
                    st.markdown(res["respuesta"])
                else:
                    st.warning(res.get("aviso") or rc.MSG_SIN_EVIDENCIA)
                mostrar_fragmentos(res["fragmentos"])

            elif reg["herramienta"] == "generar_pdf_reporte":
                res = reg["resultado"]
                st.success("PDF generado correctamente.")
                st.download_button("⬇️ Descargar reporte PDF", data=res["pdf_bytes"],
                                   file_name="reporte_reglamentos_unalm.pdf",
                                   mime="application/pdf")
                rag = res.get("rag", {})
                if rag.get("respuesta"):
                    with st.expander("Ver contenido incluido en el PDF"):
                        st.markdown(rag["respuesta"])

            elif reg["herramienta"] == "buscar_web":
                res = reg["resultado"]
                if res["resultados"]:
                    st.info("Resultados de fuentes externas (no oficiales). "
                            "Verifica siempre en los portales de la UNALM.")
                    for r in res["resultados"]:
                        st.markdown(f"- [{r['titulo']}]({r['enlace']}) — {r['resumen']}")
                else:
                    st.warning(reg["error"])

            if reg["error"] and reg["herramienta"]:
                st.caption(f"Nota: {reg['error']}")

# ...........................................................................
with tab_subir:
    st.subheader("Incorporar nuevos documentos al índice")
    st.markdown("Sube un PDF (por ejemplo, otro reglamento). El texto se fragmenta con la "
                "misma configuración de la ingestión (500 tokens, solapamiento 75) y se "
                "omiten automáticamente los fragmentos ya indexados.")
    archivos = st.file_uploader("Selecciona uno o más PDF", type=["pdf"],
                                accept_multiple_files=True)
    if st.button("Indexar documentos", key="btn_subir"):
        if not archivos:
            st.warning("Primero selecciona al menos un archivo PDF.")
        else:
            for arch in archivos:
                with st.spinner(f"Procesando {arch.name}…"):
                    try:
                        stats = rc.incorporar_pdf(arch.read(), arch.name)
                        st.success(
                            f"**{arch.name}**: {stats['paginas']} páginas, "
                            f"{stats['chunks_nuevos']} fragmentos nuevos, "
                            f"{stats['chunks_duplicados_omitidos']} duplicados omitidos.")
                    except Exception as e:  # noqa: BLE001
                        st.error(f"No se pudo procesar {arch.name}: {e}")
            st.info("Los documentos subidos ya están disponibles para las consultas.")

st.divider()
st.caption("Proyecto Final — Ciencia de Datos II · Sistema RAG sobre reglamentos UNALM · "
           "Las respuestas requieren validación humana en decisiones sensibles.")
