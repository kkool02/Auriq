# Auriq Frontend Rules

- Use `streamlit-shadcn-ui` (`import streamlit_shadcn_ui as ui`) for top navigation tabs, KPI metric cards, static summary cards, status badges, buttons, inputs, selects, and structured data tables.
- Assign a unique, explicit `key="..."` string to every single `ui.*` widget call.
- Never pass raw JSX/React tags (`<div>`, `<span>`, `className`) inside `ui.*` calls.
- Never nest native Streamlit interactive, media, download, or plot widgets (`st.slider`, `st.audio`, `st.audio_input`, `st.file_uploader`, `st.plotly_chart`, `st.download_button`, `st.number_input`, `st.checkbox`) inside `ui.card()` or `ui.elements()` context managers. Use `ui.card()` only for text/KPI summaries; place native widgets in `st.columns()` or `st.container(border=True)`.
- Keep `import matplotlib; matplotlib.use('Agg')` near the top of `dsp_engine.py`, before any `matplotlib.pyplot` import.
- Preserve all DSP, audio-source, hearing-loss simulation, caching, and listener-study persistence logic when changing the frontend.
