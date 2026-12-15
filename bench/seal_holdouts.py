#!/usr/bin/env python3
"""Seal contiguous non-overlapping document-block blind-holdout manifests (Wall 4).

MUST run BEFORE fitting any activation mean, covariance, SigmaCone-Init warp,
JumpReLU threshold, or MoE router bias. Drops attention-sink BOS / first-2 tokens
deterministically across all baselines identically.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from datasets import load_dataset

from relu_cone.stats import sha256_bytes

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "results" / "holdout_manifests"


def _seal_document_blocks(
    dataset_id: str,
    config_name: str,
    docs: list[str],
    *,
    train_frac: float = 0.50,
    val_frac: float = 0.10,
    min_chars: int = 120,
    max_docs: int = 600,
    drop_first_tokens: int = 2,
) -> dict[str, Any]:
    """Filter non-empty documents and seal contiguous non-overlapping train/val/blind_holdout."""
    cleaned = [d.strip() for d in docs if len(d.strip()) >= min_chars][:max_docs]
    n = len(cleaned)
    if n < 20:
        raise RuntimeError(f"Insufficient documents ({n}) for {dataset_id}/{config_name}")

    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_holdout = n - n_train - n_val

    train_docs = cleaned[:n_train]
    val_docs = cleaned[n_train : n_train + n_val]
    holdout_docs = cleaned[n_train + n_val :]

    # Verify strict zero overlap between splits by content hash
    h_tr = {sha256_bytes(d.encode("utf-8")) for d in train_docs}
    h_va = {sha256_bytes(d.encode("utf-8")) for d in val_docs}
    h_ho = {sha256_bytes(d.encode("utf-8")) for d in holdout_docs}
    # Deduplicate any exact holdout/val copies that also appeared in train
    val_docs = [d for d in val_docs if sha256_bytes(d.encode("utf-8")) not in h_tr]
    holdout_docs = [
        d
        for d in holdout_docs
        if sha256_bytes(d.encode("utf-8")) not in h_tr
        and sha256_bytes(d.encode("utf-8")) not in h_va
    ]

    manifest_body = {
        "dataset_id": dataset_id,
        "config_name": config_name,
        "split_policy": "contiguous_non_overlapping_document_blocks",
        "drop_first_k_tokens": drop_first_tokens,
        "train_only_centering_and_covariance": True,
        "counts": {
            "total_selected": n,
            "train_docs": len(train_docs),
            "val_docs": len(val_docs),
            "blind_holdout_docs": len(holdout_docs),
        },
        "ranges": {
            "train": [0, n_train],
            "val": [n_train, n_train + n_val],
            "blind_holdout": [n_train + n_val, n],
        },
        "split_sha256": {
            "train": sha256_bytes("\n".join(train_docs).encode("utf-8")),
            "val": sha256_bytes("\n".join(val_docs).encode("utf-8")),
            "blind_holdout": sha256_bytes("\n".join(holdout_docs).encode("utf-8")),
        },
        "train_docs": train_docs,
        "val_docs": val_docs,
        "blind_holdout_docs": holdout_docs,
    }
    _ = (n_holdout, h_ho)
    canonical = json.dumps(manifest_body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    manifest_body["manifest_sha256"] = sha256_bytes(canonical)
    return manifest_body


def seal_wikitext2(out_dir: Path) -> Path:
    """Seal WikiText-2 contiguous document-block manifest from local HF cache."""
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    ds_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

    def group_articles(rows: Any) -> list[str]:
        articles: list[str] = []
        buf: list[str] = []
        for row in rows:
            txt = str(row["text"])
            if txt.startswith(" = ") and not txt.startswith(" = = ") and buf:
                articles.append("\n".join(buf))
                buf = [txt]
            else:
                if txt.strip():
                    buf.append(txt)
        if buf:
            articles.append("\n".join(buf))
        return articles

    # Keep official HF train/val/test boundaries intact (strictly contiguous & non-overlapping)
    tr_arts = [a.strip() for a in group_articles(ds_tr) if len(a.strip()) >= 200][:260]
    va_arts = [a.strip() for a in group_articles(ds_va) if len(a.strip()) >= 200][:60]
    te_arts = [a.strip() for a in group_articles(ds_te) if len(a.strip()) >= 200][:120]

    # Exact de-duplication guard across train/val/test
    tr_hashes = {sha256_bytes(a.encode("utf-8")) for a in tr_arts}
    va_arts = [a for a in va_arts if sha256_bytes(a.encode("utf-8")) not in tr_hashes]
    va_hashes = {sha256_bytes(a.encode("utf-8")) for a in va_arts}
    te_arts = [
        a
        for a in te_arts
        if sha256_bytes(a.encode("utf-8")) not in tr_hashes
        and sha256_bytes(a.encode("utf-8")) not in va_hashes
    ]

    manifest: dict[str, Any] = {
        "dataset_id": "Salesforce/wikitext",
        "config_name": "wikitext-2-raw-v1",
        "split_policy": "official_contiguous_article_blocks_deduped",
        "drop_first_k_tokens": 2,
        "train_only_centering_and_covariance": True,
        "counts": {
            "train_docs": len(tr_arts),
            "val_docs": len(va_arts),
            "blind_holdout_docs": len(te_arts),
        },
        "split_sha256": {
            "train": sha256_bytes("\n".join(tr_arts).encode("utf-8")),
            "val": sha256_bytes("\n".join(va_arts).encode("utf-8")),
            "blind_holdout": sha256_bytes("\n".join(te_arts).encode("utf-8")),
        },
        "train_docs": tr_arts,
        "val_docs": va_arts,
        "blind_holdout_docs": te_arts,
    }
    manifest["manifest_sha256"] = sha256_bytes(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    )
    out_path = out_dir / "wikitext2_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_path


def seal_fineweb_edu(out_dir: Path, max_docs: int = 360) -> Path | None:
    """Seal FineWeb-Edu (sample-10BT streaming slice) contiguous document-block manifest."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    try:
        stream = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        docs: list[str] = []
        for row in stream:
            txt = str(row.get("text", "")).strip()
            if len(txt) >= 300:
                docs.append(txt[:2400])
            if len(docs) >= max_docs:
                break
        manifest = _seal_document_blocks(
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            docs,
            train_frac=0.55,
            val_frac=0.10,
            min_chars=250,
            max_docs=max_docs,
            drop_first_tokens=2,
        )
        out_path = out_dir / "fineweb_edu_manifest.json"
        out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        return out_path
    except Exception as exc:
        print(f"WARN: FineWeb-Edu streaming unavailable ({exc}); skipping fineweb_edu manifest.")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Seal blind-holdout manifests before any training.")
    ap.add_argument("--out-dir", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--skip-fineweb", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wt_path = seal_wikitext2(args.out_dir)
    wt_data = json.loads(wt_path.read_text(encoding="utf-8"))
    print(
        f"SEALED {wt_path.name}: counts={wt_data['counts']} sha256={wt_data['manifest_sha256'][:16]}"
    )

    if not args.skip_fineweb:
        fw_path = seal_fineweb_edu(args.out_dir)
        if fw_path is not None:
            fw_data = json.loads(fw_path.read_text(encoding="utf-8"))
            print(
                f"SEALED {fw_path.name}: counts={fw_data['counts']} "
                f"sha256={fw_data['manifest_sha256'][:16]}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
