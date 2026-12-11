"""Pulls Sophie's (soapytofu) open PRs on the eddykang06/*-opd* model repos: downloads each PR's current revision to
<dest>/<repo>/pr-<n>, checks every file against the PR's SHA256SUMS (paths relative to the manifest's directory), and
merges the PR if all match and its revision has not moved; otherwise it stays open. Prints one log line per PR pulled,
and for a verified one the newest checkpoint directory (run/ckpt/global_step_<latest>) to resume OPD from.
    python prs.py <dest>"""

import hashlib
import sys
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

dest = Path(sys.argv[1])
log = dest / "prs.log"
seen = log.read_text() if log.exists() else ""  # a revision already pulled is not pulled again
api = HfApi()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def mismatches(local: Path) -> list[str]:
    manifests = list(local.rglob("SHA256SUMS"))
    if not manifests:
        return ["no SHA256SUMS"]
    out = []
    for manifest in manifests:
        for line in manifest.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            f = manifest.parent / name.lstrip("*")
            if not f.is_file():
                out.append(f"missing {f.relative_to(local)}")
            elif sha256(f) != digest:
                out.append(f"checksum {f.relative_to(local)}")
    return out


for model in api.list_models(author="eddykang06", search="opd"):
    if "-opd" not in model.id:
        continue
    for pr in api.get_repo_discussions(model.id):
        if not pr.is_pull_request or pr.status != "open" or pr.author != "soapytofu":
            continue
        revision = api.model_info(model.id, revision=f"refs/pr/{pr.num}").sha
        if f"{model.id}#{pr.num} {revision[:7]}" in seen:
            continue
        local = dest / model.id.split("/")[1] / f"pr-{pr.num}"
        snapshot_download(model.id, revision=revision, local_dir=local)
        bad = mismatches(local)
        head = f"{datetime.now():%m-%d %H:%M} {model.id}#{pr.num} {revision[:7]}"
        if bad:
            print(f"{head} not verified, left open: {len(bad)} problems, e.g. {'; '.join(bad[:3])}")
            continue
        if api.model_info(model.id, revision=f"refs/pr/{pr.num}").sha != revision:
            print(f"{head} verified, not merged: the PR moved since the download")
            continue
        api.merge_pull_request(model.id, pr.num, comment=f"Verified against SHA256SUMS at {revision[:7]} and merged.")
        steps = [int(p.read_text()) for p in local.rglob("latest_checkpointed_iteration.txt") if ".cache" not in p.parts]
        ckpt = [str(p) for p in local.rglob(f"global_step_{max(steps)}") if p.is_dir() and ".cache" not in p.parts] if steps else []
        print(f"{head} verified, merged; newest checkpoint {ckpt[0] if ckpt else 'none'}")
