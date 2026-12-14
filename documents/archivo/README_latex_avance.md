# 📄 Plantillas LaTeX para Informe de Avance y Presentación (PCG 2026-2)

Este directorio contiene las plantillas y documentos formales en LaTeX desarrollados para el **Proyecto Computacional Guiado (PCG)**:
> **"Mejorando la Consistencia Espacio-Temporal de LLMs utilizando Modelos Basados en Agentes (ABM)"**  
> **Alumno:** Walter Andrés Zárate Solar  
> **Profesor Guía:** Dr. Pedro Pinacho Davidson  
> **Institución:** Universidad de Concepción

El material sintetiza exhaustivamente el estado del arte a partir de la literatura completa del proyecto:
* `REVISION.pdf`: Revisión sistemática de alcance (Scoping Systematic Review, 102 estudios, taxonomía de 4 niveles).
* `ALFWorld-paper.pdf` (ICLR 2021): Alineación entre razonamiento abstracto en TextWorld y ejecución corporizada.
* `LLMDP-paper.pdf` (2023): Planificación dinámica neurosimbólica desacoplada de la ventana de contexto.
* `MazeEval-paper.pdf` (2025): Prueba empírica del 100% de fallas por bucles infinitos en toma de decisión secuencial y necesidad de memoria hipocampal externa.
* `SpaMEM-paper.pdf` (2026): Diagnóstico de la "Disonancia Espacio-Temporal", la "Dependencia de Andamiaje Simbólico" y el "Secuestro Perceptual" ante cambios dinámicos.
* `Propuesta_PCG.pdf` y `Plan_de_Trabajo.pdf`: Formulación oficial, Backlog de 12 HUs y Roadmap de 7 Sprints.

Cumple de forma estricta con los dos documentos de evaluación:
1. **Escala de Madurez Tecnológica (TRL - InnovaChile de Corfo)**.
2. **Rúbrica de Evaluación – Presentación de Avances (Puntaje Total: 30 puntos)**.

---

## 📁 Estructura del Directorio

```text
documents/latex/
├── README.md                      # Esta guía de uso y justificación de rúbrica
├── shared/
│   └── referencias.bib            # Bibliografía BibTeX completa (15+ citas clave)
├── informe_avance/                # Documento formal escrito (Artículo / Reporte UdeC)
│   ├── main.tex                   # Archivo maestro compilable
│   ├── figures/
│   │   ├── arquitectura_llm_abm.tikz   # Diagrama TikZ de acoplamiento bidireccional
│   │   ├── trl_progression.tikz        # Diagrama TikZ de escala TRL 2 -> TRL 4
│   │   └── roadmap_gantt.tikz          # Diagrama TikZ del cronograma de 7 Sprints
│   └── sections/
│       ├── 01_introduccion_problema.tex  # Contexto, origen del problema, context rot y objetivos (5 pts)
│       ├── 02_estado_del_arte.tex        # Taxonomía de 4 niveles, 102 estudios y papers
│       ├── 03_metodologia_y_defensa.tex  # Defensa teórica/práctica, alternativas y sesgos (10 pts)
│       ├── 04_nivel_trl.tex              # Justificación TRL 2 a TRL 4 según Corfo
│       ├── 05_planificacion_y_avances.tex# Backlog (65 pts), Roadmap y avance actual (10 pts)
│       └── 06_conclusiones_y_siguientes_pasos.tex
└── presentacion_avance/           # Presentación en diapositivas (Beamer 16:9)
    ├── main.tex                   # Archivo maestro Beamer
    └── sections/
        ├── 01_problema_objetivos.tex     # Contexto espacial, ceguera nativa del LLM, problema y objetivos
        ├── 02_estado_del_arte_sintesis.tex # Taxonomía y síntesis visual
        ├── 03_defensa_metodologica.tex   # Arquitectura y alternativas descartadas
        ├── 04_trl_progreso.tex           # Madurez tecnológica TRL
        ├── 05_planificacion_roadmap.tex  # Backlog y cronograma
        └── 06_respaldo_preguntas.tex     # Backup slides para preguntas de la comisión (5 pts)
```

---

## 🎯 Cumplimiento de la Rúbrica de Evaluación (30 Puntos)

| Criterio Evaluado | Puntaje | Dónde se aborda en el Informe | Dónde se aborda en Beamer | Estrategia de Defensa |
| :--- | :---: | :--- | :--- | :--- |
| **Claridad del problema y objetivos** | **5 pts** | Sección 1 (`01_introduccion_problema.tex`) | Diapositivas 3 a 7 | Contexto espacial (laberintos, habitaciones, contención), ceguera espacial nativa del LLM (carencia de sustrato hipocampal), bucles cónicos y los 4 Objetivos Específicos. |
| **Defensa de decisiones metodológicas** | **10 pts** | Sección 3 (`03_metodologia_y_defensa.tex`) | Diapositivas 11 a 14 | Justificar por qué ABM como memoria viva y TextWorld como sandbox. Explicar las **3 alternativas descartadas** (context stuffing, RAG, grafos estáticos) y abordar **desafíos metodológicos** (observabilidad parcial, autonomía epistémica del modelo y robustez en SLMs). |
| **Planificación del trabajo** | **10 pts** | Sección 5 (`05_planificacion_y_avances.tex`) | Diapositivas 11 a 13 | Exponer el Backlog formal (HU-00 a HU-11, 65 pts), Roadmap de 7 Sprints, avance actual al 11 de Octubre ($47.7\%$) y factibilidad a Diciembre. |
| **Comunicación oral y preguntas** | **5 pts** | Estructura formal y claridad expositiva | Diapositivas 14 a 18 (Backup Slides) | Utilizar las diapositivas de respaldo preparadas específicamente para responder dudas complejas de la comisión. |

---

## 🔬 Cumplimiento del Requerimiento de Madurez Tecnológica (TRL Corfo)

En cumplimiento de la guía de InnovaChile de Corfo:
* **Nivel de Entrada (Postulación): TRL 2 (Concepto tecnológico formulado)**  
  *Justificación:* El proyecto inició con la formulación de la hipótesis de que un simulador ABM subsanaría la degradación de contexto en LLMs, sin contar aún con validación empírica ni software integrado.
* **Nivel Intermedio (Hito Actual - Sprint 3 completado): TRL 3 (Prueba de concepto experimental)**  
  *Justificación:* Componentes implementados y validados a nivel de laboratorio de forma individual (sandbox TextWorld, baseline RAG con Chroma, baseline clásico, panel de representación gráfica y motor de pruebas).
* **Nivel de Término (Cierre Semestre - Diciembre 2026): TRL 4 (Tecnología validada en laboratorio)**  
  *Justificación:* Integración funcional completa del sistema (LLM interactuando bidireccionalmente con el ABM en TextWorld) evaluado empíricamente en velocidad, consumo de tokens y reducción de alucinaciones mediante el motor `TestRunnerEngine`.

---

## 🚀 Instrucciones de Compilación

### Opción 1: En Overleaf
1. Comprime la carpeta `latex/` en un archivo `.zip` (o sube individualmente las carpetas).
2. Crea un nuevo proyecto en [Overleaf](https://www.overleaf.com/) seleccionando *"Upload Project"*.
3. Para compilar el informe: configura como archivo principal (`Root document`) a `informe_avance/main.tex` con compilador **pdfLaTeX**.
4. Para compilar la presentación: configura como archivo principal a `presentacion_avance/main.tex`.

### Opción 2: En Linux / macOS / Windows (Local)
Si cuentas con TeX Live, MacTeX o MiKTeX instalado:

```bash
# Compilar el Informe Escrito
cd documents/latex/informe_avance
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

# Compilar la Presentación Beamer
cd ../presentacion_avance
pdflatex main.tex
pdflatex main.tex
```
