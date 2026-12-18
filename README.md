# Sistema inteligente de consulta de reglamentos UNALM (LLMs + RAG + AI Agent)

Proyecto Final — Ciencia de Datos II
Universidad Nacional Agraria La Molina (UNALM)

**Integrantes:**

- Mayra Medina — Datos, ingestión, embeddings y base vectorial (notebooks 01–03)
- Alonso Untiveros — Pipeline RAG, comparación de LLMs y evaluación (notebook 04)
- Renzo Tovar — Agente inteligente, aplicación Streamlit y despliegue (notebook 05, `app_streamlit/`)

**Aplicación desplegada:** https://proyectofinalcd2-ky8y8mtbeovnuz7mlmrb3p.streamlit.app/

## 1. Caso de aplicación

Asistente virtual educativo que responde preguntas de estudiantes sobre los
**reglamentos oficiales de la UNALM** (grados y títulos, prácticas preprofesionales,
tesis, revalidación y reglamento de estudiantes), con respuestas **citadas al
documento, artículo y página**, y un **agente** capaz de ejecutar tareas:
generar reportes en PDF y buscar información externa en la web.

**Área del enunciado:** Educación — consultar reglamentos y generar reportes académicos.

## 2. Arquitectura

```
PDFs (5 reglamentos) → limpieza (PyMuPDF/OCR) → chunking (por artículo / por tamaño 500 tok, overlap 75)
→ embeddings (MiniLM 384d / multilingual-e5-base 768d) → ChromaDB (2 colecciones, metadatos)

Consulta → recuperación Top-k (distancia coseno) → contexto + prompt → LLM → respuesta con fuentes

Solicitud → Agente → selección de herramienta → ejecución → resultado (con trazabilidad)
```

| Componente | Implementación |
|---|---|
| LLM 1 | Gemini (evaluación: `gemini-2.5-flash`; app desplegada: `gemini-3.5-flash-lite`, configurable con la variable `GEMINI_MODEL`) |
| LLM 2 | Llama 3.2 1B Instruct (local, llama.cpp, GGUF Q4_K_M) |
| Embeddings | `all-MiniLM-L6-v2` (384 dims) vs `multilingual-e5-base` (768 dims, prefijos `query:`/`passage:`) |
| Base vectorial | ChromaDB persistente, 425 fragmentos, distancia coseno |
| RAG | Recuperación Top-k + generación condicionada al contexto, con fuentes |
| Agente | 3 herramientas: `consultar_reglamento()`, `generar_pdf_reporte()`, `buscar_web()` |
| Interfaz | Streamlit (`app_streamlit/app.py`) |

## 3. Datos

Corpus de **5 reglamentos oficiales de la UNALM** (documentos públicos, 97 páginas,
425 fragmentos). Registro de origen en `datos/procesados/inventario_documentos.csv`
y guía de la base vectorial en `datos/LEEME_vector_db.md`.

| Documento | Resolución |
|---|---|
| Reglamento de Estudiantes de Pregrado y Posgrado | 0292-2016-CU-UNALM |
| Reglamento de Grados y Títulos | 0339-2022-CU-UNALM |
| Reglamento Institucional de Prácticas Preprofesionales | 0211-2022-CU-UNALM |
| Reglamento de Tesis | 0398-2025-CU-UNALM |
| Reglamento de Revalidación de Grados y Títulos | 0340-2022-CU-UNALM |

Cada fragmento conserva metadatos: documento, resolución, artículo, página(s),
método de chunking y número de tokens.

## 4. Estructura del repositorio

```
├── 01_ingestion.ipynb      Carga, limpieza, metadatos y chunking
├── 02_embeddings.ipynb     Vectorización y comparación de 2 configuraciones
├── 03_vector_db.ipynb      Indexación y consultas vectoriales (ChromaDB)
├── 04_rag.ipynb            Pipeline RAG, comparación Gemini vs Llama y evaluación
├── 05_agent.ipynb          Herramientas, agente y pruebas
├── app_streamlit/
│   ├── app.py              Aplicación Streamlit (interfaz principal)
│   ├── rag_core.py         Núcleo: recuperación, RAG, herramientas y agente
│   └── chroma_db/          Base vectorial persistente (425 fragmentos)
├── datos/                  PDFs originales, procesados y documentación
├── evaluacion/             Consultas de prueba, respuestas y valoración humana
├── requirements.txt
├── .env.example            Ejemplo de configuración sin secretos
└── README.md
```

## 5. Ejecución local

```bash
pip install -r requirements.txt
cp .env.example .env        # y pega tu GEMINI_API_KEY
streamlit run app_streamlit/app.py
```

## 6. Despliegue en Streamlit Cloud

1. Subir este repositorio a GitHub (la carpeta `app_streamlit/chroma_db/` ya incluye
   la base vectorial, no hace falta regenerarla).
2. En [share.streamlit.io](https://share.streamlit.io): **New app** → seleccionar el
   repositorio → archivo principal: `app_streamlit/app.py`.
3. En **Settings → Secrets** agregar:
   ```toml
   GEMINI_API_KEY = "tu_clave"
   ```
4. Deploy. La app carga el modelo de embeddings MiniLM en el primer arranque
   (~1 minuto).

> Nota: la app usa la colección **MiniLM** (384 dims) por ser ligera para la nube;
> la comparación con **e5-base** (768 dims) está documentada en los notebooks 02–04.

## 7. Funciones de la aplicación

1. **Subir documentos**: indexa PDFs nuevos con la misma configuración de chunking,
   omitiendo fragmentos duplicados (id = hash del contenido).
2. **Consulta RAG**: respuesta con fuentes y fragmentos recuperados visibles.
3. **Agente**: muestra la herramienta seleccionada, sus entradas, el resultado
   (incluye descarga de PDF) y el manejo de errores.
4. **Mensajes claros** ante errores o ausencia de información (umbral de distancia
   configurable en la barra lateral).

## 8. Resultados principales

- **Recuperación**: comparación de k y de las dos configuraciones de embeddings en
  los notebooks 02–03 (distancia coseno; menor = más cercano).
- **Generación** (12 preguntas, valoración humana 0–2 por dimensión):
  - **Gemini 2.5 Flash: 87.5 %** del puntaje máximo (63/72), ~5.8 s por respuesta.
  - **Llama 3.2 1B (local): 56.9 %** (41/72), ~62 s por respuesta.
  - Configuración final elegida: **Gemini + e5-base** para calidad; la app desplegada
    usa MiniLM por restricciones de memoria de la nube.
- Detalle en `evaluacion/` y gráficos en la presentación del proyecto.

## 9. Limitaciones

- El corpus cubre solo 5 reglamentos; preguntas sobre otros trámites reciben
  "sin evidencia suficiente".
- El agente selecciona herramientas con reglas (patrones), no con un LLM enrutador;
  solicitudes ambiguas pueden requerir reformulación.
- `buscar_web()` devuelve fuentes externas no oficiales: siempre verificar en los
  portales de la UNALM.
- Las respuestas del LLM requieren validación humana en decisiones sensibles.

## 10. Seguridad y uso responsable

- Solo documentos públicos oficiales; sin datos personales.
- La clave API se lee de variables de entorno / secrets; nunca se incluye en el código.
- El sistema declara falta de evidencia en lugar de inventar respuestas.
