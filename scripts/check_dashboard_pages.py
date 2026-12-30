"""Visit every dashboard page with Streamlit AppTest and report exceptions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = [
    "Overview",
    "Image Detection",
    "Video Detection",
    "Tracking and Counting",
    "Analytics",
    "Live RTSP Camera",
    "Model Comparison",
    "Autonomous Annotation Results",
    "Evaluation and Performance Reports",
    "Export Centre",
]


def main() -> int:
    print("VT_DETECTOR_BACKEND =", os.environ.get("VT_DETECTOR_BACKEND", "(unset)"))
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    at.run()
    print("initial exceptions:", len(list(at.exception)))
    for exc in at.exception:
        print("  ", exc)
    def _nav_radio():
        for radio in at.radio:
            if "Overview" in list(radio.options):
                return radio
        return None

    nav = _nav_radio()
    options = list(nav.options) if nav is not None else []
    print("pages:", options)
    failed = 0
    for page in PAGES:
        navigation = _nav_radio()
        navigation.set_value(page).run()
        exceptions = list(at.exception)
        print(f"page {page!r}: exceptions={len(exceptions)}")
        for exc in exceptions:
            print("  ", exc)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())