"""Pack verified raw A/B files. Identical trajectory bodies share one ZIP member."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


def pack(directory):
    destination = directory / "trajectories.zip"
    if destination.exists():
        return
    completed = json.loads((directory / "completed.json").read_text())
    pairs = sorted(directory.glob("w*_r*"))
    if len(pairs) != completed["pairs"]:
        raise ValueError(f"Cannot pack incomplete collection in {directory}")
    temporary = destination.with_suffix(".packing")
    index = {}
    seen = {}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for pair in pairs:
            record = json.loads((pair / "pair.json").read_text())
            members = {}
            for arm in ("A", "B"):
                path = pair / f"{arm}.csv.gz"
                # Hash the decoded CSV because gzip may carry a different timestamp.
                content_hash = sha256(gzip.decompress(path.read_bytes())).hexdigest()
                if content_hash not in seen:
                    member = f"series/{pair.name}_{arm}.csv.gz"
                    archive.write(path, member, compress_type=ZIP_STORED)
                    seen[content_hash] = member
                members[arm] = {"member": seen[content_hash], "csv_sha256": content_hash}
                for suffix in ("initial_states.csv", "fmi.log"):
                    archive.write(pair / f"{arm}_{suffix}", f"pairs/{pair.name}/{arm}_{suffix}")
            index[pair.name] = {"audit": record, "arms": members}
        archive.writestr("index.json", json.dumps(index, indent=2))
    with ZipFile(temporary) as archive:
        broken = archive.testzip()
        if broken is not None or len(json.loads(archive.read("index.json"))) != len(pairs):
            raise ValueError(f"Archive failed verification in {directory}: {broken}")
        for expected, member in seen.items():
            if sha256(gzip.decompress(archive.read(member))).hexdigest() != expected:
                raise ValueError(f"Decoded CSV hash failed for {member}")
    temporary.replace(destination)
    # All source data and logs now have verified archive members.
    for pair in pairs:
        shutil.rmtree(pair)
