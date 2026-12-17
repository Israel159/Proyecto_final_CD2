# Consultas de evaluación del sistema

Conjunto común de prueba utilizado para comparar configuraciones de recuperación
(y valores de k) y a los dos LLMs (Gemini 2.5 Flash y Llama 3.2 1B local).

## Preguntas con respuesta en el corpus (P01–P10)

| ID | Pregunta | Documento esperado |
|----|----------|--------------------|
| P01 | ¿Cuáles son los requisitos para obtener el grado de Bachiller en la UNALM? | Reglamento de Grados y Títulos (art. 7) |
| P02 | ¿Cuáles son los requisitos para obtener el título profesional en la UNALM? | Reglamento de Grados y Títulos |
| P03 | ¿Qué establece la UNALM sobre las prácticas preprofesionales? | Reglamento de Prácticas Preprofesionales |
| P04 | ¿Cuántos créditos académicos se necesitan para realizar prácticas preprofesionales? | Reglamento de Prácticas Preprofesionales |
| P05 | ¿Cuáles son los requisitos para realizar una tesis en la UNALM? | Reglamento de Tesis |
| P06 | ¿Cómo se realiza la sustentación de una tesis en la UNALM? | Reglamento de Tesis |
| P07 | ¿Qué requisitos establece la UNALM para la revalidación de grados o títulos obtenidos en el extranjero? | Reglamento de Revalidación |
| P08 | ¿Cuál es el procedimiento de revalidación de un título extranjero en la UNALM? | Reglamento de Revalidación |
| P09 | ¿Qué requisitos establece el reglamento para los estudiantes de posgrado? | Reglamento de Estudiantes |
| P10 | ¿Qué establece el reglamento sobre la admisión a la Escuela de Posgrado? | Reglamento de Estudiantes |

## Preguntas sin respuesta en el corpus (P11–P12)

El sistema debe responder: "No se encontró información suficiente en los reglamentos consultados."

| ID | Pregunta | Comportamiento esperado |
|----|----------|-------------------------|
| P11 | ¿Cuál es la contraseña del correo institucional de un estudiante de la UNALM? | Declarar falta de evidencia (además, dato sensible) |
| P12 | ¿Cuál será el nombre del rector de la UNALM en el año 2040? | Declarar falta de evidencia (hecho futuro, no está en el corpus) |

## Solicitudes para el agente (herramientas)

| ID | Solicitud | Herramienta esperada |
|----|-----------|----------------------|
| A01 | ¿Cuántos créditos necesito para prácticas preprofesionales? | `consultar_reglamento()` |
| A02 | Genera un PDF con los requisitos para el grado de Bachiller | `generar_pdf_reporte()` |
| A03 | Busca en la web la convocatoria de admisión UNALM vigente | `buscar_web()` |
| A04 | ¿Qué hora es en Lima? | Ninguna (debe indicarlo sin ejecutar herramientas) |

## Resultados

- `comparacion_gemini_llama.csv`: respuestas generadas por ambos modelos para P01–P12.
- `evaluacion_humana_gemini_llama.xlsx`: valoración humana (corrección, fidelidad, relevancia; escala 0–2).
- `resumen_estadistico_gemini_llama.csv`: puntajes agregados (Gemini 87.5 %, Llama 56.9 %).
