from pathlib import Path

def test_no_raw_data_in_repository():
    root = Path(__file__).parents[1]
    forbidden = {"raw", "trajectories.npz", "splits.npz"}
    assert not any(p.name in forbidden for p in root.rglob("*") if p.is_file())
