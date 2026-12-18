"""
rag_core.py — Núcleo compartido del sistema RAG + Agente (UNALM)
Ciencia de Datos II — Proyecto Final

Contiene:
- Conexión a la base vectorial ChromaDB (colecciones reglamentos_minilm / reglamentos_e5)
- Recuperación semántica Top-k
- Prompt del sistema y generación con Gemini
- Herramientas del agente: consultar_reglamento, generar_pdf_reporte, buscar_web
- Enrutador de solicitudes (selección de herramienta) y clase Agente
"""

import hashlib
import io
import os
import re
import time
from datetime import datetime

import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

RUTA_CHROMA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLECCION_POR_DEFECTO = "reglamentos_minilm"   # 384 dims, sin prefijo (ligera para la nube)
MODELO_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"
# gemini-2.5-flash fue retirado para usuarios nuevos; se usa gemini-3.5-flash-lite.
# Se puede sobreescribir con la variable de entorno GEMINI_MODEL.
MODELO_GEMINI = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Umbral de distancia coseno (MiniLM): las consultas pertinentes quedan ~0.30-0.38
# y las ajenas al corpus ~0.45+. Ajustable desde la interfaz.
UMBRAL_DISTANCIA = 0.42

PROMPT_SISTEMA = """
Eres un asistente académico especializado en los reglamentos
de la Universidad Nacional Agraria La Molina (UNALM).

Tu función es responder preguntas utilizando exclusivamente
la información proporcionada en los fragmentos recuperados.

REGLAS OBLIGATORIAS:

1. Utiliza únicamente la información del CONTEXTO.
2. No inventes requisitos, artículos, fechas ni procedimientos.
3. Si la información no está en el contexto, responde:
   "No se encontró información suficiente en los reglamentos consultados."
4. Cita siempre el documento, artículo y página.
5. Si existen varias disposiciones, explica sus diferencias.
6. Responde en español de manera clara, precisa y ordenada.
7. No utilices conocimientos externos para completar respuestas.
8. No presentes disposiciones históricas como si estuvieran vigentes
   sin evidencia suficiente.

FORMATO DE RESPUESTA:

Respuesta:
[Explicación fundamentada]

Fuentes:
- Documento:
- Artículo:
- Página:
"""

MSG_SIN_EVIDENCIA = "No se encontró información suficiente en los reglamentos consultados."

# ---------------------------------------------------------------------------
# Carga de recursos (con caché simple para no recargar)
# ---------------------------------------------------------------------------

_cache = {}


def cargar_modelo_embeddings():
    if "modelo" not in _cache:
        _cache["modelo"] = SentenceTransformer(MODELO_EMBEDDINGS)
    return _cache["modelo"]


def cargar_coleccion(nombre=COLECCION_POR_DEFECTO):
    clave = f"col_{nombre}"
    if clave not in _cache:
        cliente = chromadb.PersistentClient(path=RUTA_CHROMA)
        _cache[clave] = cliente.get_collection(nombre)
    return _cache[clave]


# ---------------------------------------------------------------------------
# Recuperación semántica
# ---------------------------------------------------------------------------

def recuperar_fragmentos(pregunta, k=5, coleccion=COLECCION_POR_DEFECTO, metodo_chunking=None):
    """Recupera los k fragmentos más cercanos a la pregunta.

    Devuelve lista de dicts: {texto, metadatos, distancia}.
    """
    modelo = cargar_modelo_embeddings()
    col = cargar_coleccion(coleccion)
    prefijo = "query: " if "e5" in coleccion else ""
    vector = modelo.encode([prefijo + pregunta], normalize_embeddings=True).tolist()
    where = {"metodo_chunking": metodo_chunking} if metodo_chunking else None
    r = col.query(
        query_embeddings=vector,
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    fragmentos = []
    for texto, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0]):
        fragmentos.append({"texto": texto, "metadatos": meta, "distancia": float(dist)})
    return fragmentos


def hay_evidencia(fragmentos, umbral=UMBRAL_DISTANCIA):
    """True si el mejor fragmento supera el umbral de similitud."""
    return bool(fragmentos) and fragmentos[0]["distancia"] <= umbral


def construir_contexto(fragmentos):
    partes = []
    for i, f in enumerate(fragmentos, 1):
        m = f["metadatos"]
        partes.append(
            f"[Fragmento {i} | Documento: {m.get('documento','?')} | "
            f"Artículo: {m.get('articulo','?')} | Página: {m.get('pagina', m.get('pagina_inicio','?'))}]\n"
            f"{f['texto']}"
        )
    return "\n\n".join(partes)


def crear_prompt(pregunta, contexto):
    return f"""
{PROMPT_SISTEMA}

CONTEXTO DOCUMENTAL:
{contexto}

PREGUNTA DEL ESTUDIANTE:
{pregunta}

RESPUESTA:
"""


# ---------------------------------------------------------------------------
# Generación con Gemini
# ---------------------------------------------------------------------------

def generar_con_gemini(prompt, api_key=None, modelo=MODELO_GEMINI):
    """Genera texto con Gemini. Devuelve dict {respuesta, tiempo, error}."""
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return {"respuesta": None, "tiempo": 0, "error": "Falta configurar GEMINI_API_KEY."}
    try:
        from google import genai
        cliente = genai.Client(api_key=api_key)
        t0 = time.time()
        r = cliente.models.generate_content(model=modelo, contents=prompt)
        return {"respuesta": r.text, "tiempo": round(time.time() - t0, 2), "error": None}
    except Exception as e:  # noqa: BLE001 - se reporta el error al usuario
        return {"respuesta": None, "tiempo": 0, "error": f"Error al llamar a Gemini: {e}"}


# ---------------------------------------------------------------------------
# Herramientas del agente
# ---------------------------------------------------------------------------

def consultar_reglamento(pregunta, k=5, api_key=None, umbral=UMBRAL_DISTANCIA):
    """Herramienta 1: responde una pregunta usando RAG sobre los reglamentos."""
    fragmentos = recuperar_fragmentos(pregunta, k=k)
    if not hay_evidencia(fragmentos, umbral):
        return {
            "respuesta": MSG_SIN_EVIDENCIA,
            "fragmentos": fragmentos,
            "tiempo": 0,
            "aviso": "La mejor coincidencia supera el umbral de distancia.",
        }
    contexto = construir_contexto(fragmentos)
    gen = generar_con_gemini(crear_prompt(pregunta, contexto), api_key=api_key)
    if gen["error"]:
        # Degradación elegante: sin LLM se devuelven los fragmentos recuperados
        return {
            "respuesta": None,
            "fragmentos": fragmentos,
            "tiempo": gen["tiempo"],
            "aviso": gen["error"] + " Se muestran los fragmentos recuperados sin redacción.",
        }
    return {"respuesta": gen["respuesta"], "fragmentos": fragmentos,
            "tiempo": gen["tiempo"], "aviso": None}


def _limpiar_latin1(texto):
    """fpdf2 con fuentes base solo soporta latin-1: se reemplazan caracteres problemáticos."""
    reemplazos = {"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'",
                  "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u00a0": " ",
                  "\u2192": "->", "\u2264": "<=", "\u2265": ">="}
    for k, v in reemplazos.items():
        texto = texto.replace(k, v)
    return texto.encode("latin-1", errors="replace").decode("latin-1")


def generar_pdf_reporte(titulo, contenido, fuentes=None):
    """Herramienta 2: genera un reporte en PDF y devuelve los bytes."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("helvetica", "B", 16)
    pdf.multi_cell(0, 8, _limpiar_latin1(titulo))
    pdf.ln(4)
    pdf.set_font("helvetica", "", 10)
    pdf.multi_cell(0, 6, _limpiar_latin1(
        f"Generado por el asistente de reglamentos UNALM - {datetime.now():%d/%m/%Y %H:%M}"))
    pdf.ln(6)
    pdf.set_font("helvetica", "", 11)
    pdf.multi_cell(0, 6, _limpiar_latin1(contenido))
    if fuentes:
        pdf.ln(6)
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, "Fuentes", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("helvetica", "", 10)
        for f in fuentes:
            pdf.multi_cell(0, 6, _limpiar_latin1(f"- {f}"))
    return bytes(pdf.output())


def buscar_web(consulta, max_resultados=5):
    """Herramienta 3: búsqueda web complementaria (fuente externa, no oficial)."""
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS
    resultados = []
    with DDGS() as ddgs:
        for r in ddgs.text(consulta, max_results=max_resultados):
            resultados.append({
                "titulo": r.get("title", ""),
                "enlace": r.get("href", ""),
                "resumen": r.get("body", ""),
            })
    return resultados


HERRAMIENTAS = {
    "consultar_reglamento": {
        "funcion": consultar_reglamento,
        "descripcion": "Responde preguntas sobre reglamentos UNALM usando RAG (con fuentes).",
    },
    "generar_pdf_reporte": {
        "funcion": generar_pdf_reporte,
        "descripcion": "Genera un reporte en PDF con el contenido solicitado.",
    },
    "buscar_web": {
        "funcion": buscar_web,
        "descripcion": "Busca en la web información externa no incluida en los reglamentos.",
    },
}

# ---------------------------------------------------------------------------
# Enrutador de solicitudes (selección de herramienta)
# ---------------------------------------------------------------------------

_REGLAS = [
    ("generar_pdf_reporte", [r"\bpdf\b", r"\breporte\b", r"\binforme\b.*(genera|descarga|crea)",
                             r"(genera|crea|descarga|exporta).*(pdf|reporte|informe)"]),
    ("buscar_web", [r"\bweb\b", r"\binternet\b", r"\bgoogle\b", r"\bactualidad\b",
                    r"convocatoria\s+(vigente|actual|2026)", r"busca\s+(en\s+la\s+web|fuera)",
                    r"noticia"]),
    ("consultar_reglamento", [r"reglamento", r"requisito", r"cr[eé]dito", r"art[ií]culo",
                              r"pr[aá]ctica", r"tesis", r"bachiller", r"t[ií]tulo",
                              r"matr[ií]cula", r"posgrado", r"revalid", r"resoluci[oó]n",
                              r"unalm", r"estudiante", r"grado"]),
]

# Patrones de solicitudes que claramente NO corresponden a ninguna herramienta
_REGLAS_SIN_HERRAMIENTA = [r"qu[eé]\s+hora", r"clima", r"chiste", r"qui[eé]n\s+eres",
                           r"c[oó]mo\s+te\s+llamas", r"fecha\s+de\s+hoy"]


def seleccionar_herramienta(solicitud):
    """Devuelve (nombre_herramienta | None, motivo)."""
    s = solicitud.lower()
    for patron in _REGLAS_SIN_HERRAMIENTA:
        if re.search(patron, s):
            return None, "La solicitud no corresponde a ninguna herramienta disponible."
    for nombre, patrones in _REGLAS:
        for p in patrones:
            if re.search(p, s):
                return nombre, f"Coincide con el patrón /{p}/"
    # Por defecto: una pregunta general se trata como consulta al reglamento
    if s.strip().endswith("?") or len(s.split()) > 3:
        return "consultar_reglamento", "Pregunta general: se asume consulta al corpus."
    return None, "No se pudo determinar la herramienta."


# ---------------------------------------------------------------------------
# Agente
# ---------------------------------------------------------------------------

class Agente:
    """Agente simple: interpreta la solicitud, elige herramienta, ejecuta y reporta."""

    def __init__(self, api_key=None, k=5, umbral=UMBRAL_DISTANCIA):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.k = k
        self.umbral = umbral
        self.historial = []

    def ejecutar(self, solicitud):
        t0 = time.time()
        registro = {"solicitud": solicitud, "herramienta": None, "entrada": None,
                    "resultado": None, "exito": False, "error": None, "motivo": None}
        try:
            nombre, motivo = seleccionar_herramienta(solicitud)
            registro["motivo"] = motivo
            if nombre is None:
                registro["error"] = motivo
                self.historial.append(registro)
                return registro

            registro["herramienta"] = nombre

            if nombre == "consultar_reglamento":
                registro["entrada"] = {"pregunta": solicitud, "k": self.k}
                salida = consultar_reglamento(solicitud, k=self.k,
                                              api_key=self.api_key, umbral=self.umbral)
                registro["resultado"] = salida
                registro["exito"] = salida.get("respuesta") is not None or bool(salida.get("fragmentos"))
                registro["error"] = salida.get("aviso")

            elif nombre == "generar_pdf_reporte":
                # 1) obtiene el contenido con RAG y 2) lo empaqueta en PDF
                salida_rag = consultar_reglamento(solicitud, k=self.k,
                                                  api_key=self.api_key, umbral=self.umbral)
                contenido = salida_rag.get("respuesta") or (
                    "Contenido no disponible (sin clave de LLM). Fragmentos recuperados:\n\n"
                    + "\n\n".join(f["texto"][:600] for f in salida_rag.get("fragmentos", [])))
                fuentes = sorted({f["metadatos"].get("documento", "?")
                                  for f in salida_rag.get("fragmentos", [])})
                titulo = "Reporte: " + solicitud[:90]
                pdf_bytes = generar_pdf_reporte(titulo, contenido, fuentes)
                registro["entrada"] = {"titulo": titulo, "fuentes": fuentes}
                registro["resultado"] = {"pdf_bytes": pdf_bytes, "rag": salida_rag}
                registro["exito"] = True

            elif nombre == "buscar_web":
                registro["entrada"] = {"consulta": solicitud}
                resultados = buscar_web(solicitud)
                registro["resultado"] = {"resultados": resultados}
                registro["exito"] = len(resultados) > 0
                if not resultados:
                    registro["error"] = "La búsqueda web no devolvió resultados."

        except Exception as e:  # noqa: BLE001 - el agente nunca debe romperse
            registro["error"] = f"{type(e).__name__}: {e}"

        registro["tiempo_total"] = round(time.time() - t0, 2)
        self.historial.append(registro)
        return registro


# ---------------------------------------------------------------------------
# Utilidades para ingesta de nuevos documentos (función de la app Streamlit)
# ---------------------------------------------------------------------------

def _chunk_por_tamano(texto, tam_tokens=500, overlap=75):
    """Chunking por tamaño con solapamiento (misma configuración de la ingestión)."""
    palabras = texto.split()
    # aproximación 1 token ~ 0.75 palabras en español
    tam_palabras = int(tam_tokens * 0.75)
    solap = int(overlap * 0.75)
    chunks, i = [], 0
    while i < len(palabras):
        chunks.append(" ".join(palabras[i:i + tam_palabras]))
        i += max(tam_palabras - solap, 1)
    return [c for c in chunks if len(c.split()) > 10]


def extraer_texto_pdf(archivo_bytes):
    import fitz  # pymupdf
    with fitz.open(stream=archivo_bytes, filetype="pdf") as doc:
        return [(i + 1, pag.get_text()) for i, pag in enumerate(doc)]


def incorporar_pdf(archivo_bytes, nombre_archivo, coleccion=COLECCION_POR_DEFECTO):
    """Indexa un PDF nuevo evitando duplicados (id = hash del contenido del chunk).

    Devuelve dict con estadísticas de la incorporación.
    """
    modelo = cargar_modelo_embeddings()
    col = cargar_coleccion(coleccion)
    paginas = extraer_texto_pdf(archivo_bytes)
    nuevos_ids, nuevos_docs, nuevos_metas, repetidos = [], [], [], 0

    for n_pag, texto in paginas:
        for j, chunk in enumerate(_chunk_por_tamano(texto)):
            cid = "UP_" + hashlib.sha256(f"{nombre_archivo}|{chunk}".encode()).hexdigest()[:16]
            if col.get(ids=[cid])["ids"]:
                repetidos += 1
                continue
            nuevos_ids.append(cid)
            nuevos_docs.append(chunk)
            nuevos_metas.append({
                "documento": nombre_archivo, "archivo": nombre_archivo,
                "pagina": n_pag, "articulo": "No identificado",
                "metodo_chunking": "tamano", "origen": "subido_por_usuario",
            })

    if nuevos_ids:
        prefijo = "passage: " if "e5" in coleccion else ""
        vectores = modelo.encode([prefijo + d for d in nuevos_docs],
                                 normalize_embeddings=True).tolist()
        col.add(ids=nuevos_ids, documents=nuevos_docs,
                metadatas=nuevos_metas, embeddings=vectores)

    return {"paginas": len(paginas), "chunks_nuevos": len(nuevos_ids),
            "chunks_duplicados_omitidos": repetidos}
