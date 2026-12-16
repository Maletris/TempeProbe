"""Launch the TempeProbe desktop application using the Tempe interpreter."""

from pathlib import Path

from simu_v2.desktop import main


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
