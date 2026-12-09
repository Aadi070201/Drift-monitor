"""Root entrypoint for Hugging Face Spaces.

Hugging Face Streamlit Spaces run ``streamlit_app.py`` at the repository root by
default. The real app lives in ``app/streamlit_app.py``; this runs it as-is.
"""

import runpy

runpy.run_path("app/streamlit_app.py", run_name="__main__")
