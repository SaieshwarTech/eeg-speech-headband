"""Write the three synthetic example users in data/synthetic/."""
from pathlib import Path
from headband.synth import make_session, save

OUT = Path(__file__).resolve().parents[1] / "data" / "synthetic"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, uv, person in [("weak", 2.0, 1000), ("medium", 4.0, 2000), ("strong", 6.0, 3000)]:
        save(OUT / f"{name}_train.npz", make_session(18, uv, person, session=1))
        save(OUT / f"{name}_test.npz", make_session(18, uv, person, session=2))
        print("saved", name)
