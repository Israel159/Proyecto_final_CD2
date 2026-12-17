# Base vectorial UNALM (ChromaDB) — guía de uso

Contenido: `chroma_db/` (base persistente), `resumen_vector_db.json`, `resumen_colecciones.csv`,
`resultados_recuperacion.csv` (top-5 de las 5 preguntas de prueba) y `revision_manual_top1.csv` (plantilla).

## Colecciones
| Colección | Modelo | Dim. | Prefijo de consulta |
|---|---|---|---|
| reglamentos_minilm | sentence-transformers/all-MiniLM-L6-v2 | 384 | (ninguno) |
| reglamentos_e5 | intfloat/multilingual-e5-base | 768 | `query: ` |

- Ambas contienen los mismos fragmentos (mismos `chunk_id`, documentos y metadatos); solo cambian los vectores.
- Métrica: **distancia coseno** (`distancia = 1 - similitud`; menor = más cercano). No comparar valores entre modelos.
- Documento almacenado = texto original (`text`). Los vectores se calcularon sobre `text_embedding`
  (cabecera contextual + texto), con `passage: ` delante en E5.
- **Los dos criterios de chunking están en la misma colección**: filtrar con `where={"metodo_chunking": "articulo"}` o `"tamano"`.
- Metadatos: chunk_id, document_id, documento, resolucion, archivo, articulo, pagina, pagina_inicio, pagina_fin, paginas,
  titulo, capitulo, seccion, tipo_contenido, metodo_chunking, parte, total_partes, n_tokens, n_tokens_embedding, n_palabras,
  row_idx, tokens_minilm, truncado_minilm, tokens_e5, truncado_e5.

## Uso
```python
import chromadb
from sentence_transformers import SentenceTransformer

cliente = chromadb.PersistentClient(path="vector_db_unalm/chroma_db")
col = cliente.get_collection("reglamentos_e5", embedding_function=None)   # Chroma NO vectoriza: hay que enviar el vector

modelo = SentenceTransformer("intfloat/multilingual-e5-base")
q = modelo.encode(["query: ¿Cuántos créditos necesito para realizar prácticas preprofesionales?"],
                  normalize_embeddings=True)                                # con MiniLM: sin prefijo
r = col.query(query_embeddings=q.tolist(), n_results=5, include=["documents", "metadatas", "distances"])
```
