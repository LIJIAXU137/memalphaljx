#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert datasets under an input directory into JSON files, and optionally
create smaller Parquet subsets by ratio for fast debugging.

Features
- Recursively scans an input directory for files with extensions:
  .parquet, .jsonl, .json, .csv
- Converts each file into a JSON file (array of records) under output_dir,
  preserving the relative directory structure.
- Optionally creates proportionally down-sampled Parquet files (debug sets)
  under debug_output_dir using --debug_ratio.

Usage examples
1) Convert all supported files to JSON (keeps directory structure):
   python data_preprocess/convert_to_json.py \
	 --input_dir ./data \
	 --output_dir ./data_json

2) Also produce small Parquet subsets at 10% for debugging:
   python data_preprocess/convert_to_json.py \
	 --input_dir ./data \
	 --output_dir ./data_json \
	 --debug_ratio 0.1 \
	 --debug_output_dir ./data_debug

Notes
- JSON output is a JSON array (pretty-printed, UTF-8, ensure_ascii=False).
- For large files, writing a whole JSON array may be big; for convenience and
  clarity we keep it as a single .json per source. You can extend to .jsonl if needed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


SUPPORTED_EXTS = {".parquet", ".jsonl", ".json", ".csv"}


def _iter_files(root: Path, exts: Iterable[str]) -> Iterable[Path]:
	exts = {e.lower() for e in exts}
	for p in root.rglob("*"):
		if p.is_file() and p.suffix.lower() in exts:
			yield p


def _ensure_parent(path: Path) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)


def _read_as_dataframe(path: Path) -> pd.DataFrame:
	suffix = path.suffix.lower()
	if suffix == ".parquet":
		return pd.read_parquet(path)
	if suffix == ".jsonl":
		# Read jsonl to list of dicts, then DataFrame
		records: List[dict] = []
		with path.open("r", encoding="utf-8") as f:
			for line in f:
				line = line.strip()
				if not line:
					continue
				records.append(json.loads(line))
		return pd.DataFrame(records)
	if suffix == ".json":
		# Accept array-of-objects or object; turn into list of dicts
		with path.open("r", encoding="utf-8") as f:
			obj = json.load(f)
		if isinstance(obj, list):
			return pd.DataFrame(obj)
		# Single object -> wrap
		return pd.DataFrame([obj])
	if suffix == ".csv":
		return pd.read_csv(path)
	raise ValueError(f"Unsupported file extension: {suffix}")


def _write_json(df: pd.DataFrame, out_path: Path) -> None:
	_ensure_parent(out_path)
	# Convert DataFrame to records list and dump as pretty JSON
	records = df.to_dict(orient="records")
	with out_path.open("w", encoding="utf-8") as f:
		json.dump(records, f, ensure_ascii=False, indent=2)


def _make_mirrored_path(src: Path, src_root: Path, dst_root: Path, new_suffix: str) -> Path:
	rel = src.relative_to(src_root)
	return dst_root.joinpath(rel).with_suffix(new_suffix)


def convert_all_to_json(input_dir: Path, output_dir: Path, include_exts: Iterable[str]) -> List[Tuple[Path, Path]]:
	"""Convert all supported files to JSON.

	Returns a list of (src, dst_json) pairs that were written.
	"""
	written: List[Tuple[Path, Path]] = []
	for src in _iter_files(input_dir, include_exts):
		try:
			df = _read_as_dataframe(src)
			dst = _make_mirrored_path(src, input_dir, output_dir, ".json")
			_write_json(df, dst)
			print(f"[JSON] {src} -> {dst} (rows={len(df)})")
			written.append((src, dst))
		except Exception as e:
			print(f"[WARN] Failed to convert {src}: {e}")
	return written


def _write_parquet(df: pd.DataFrame, out_path: Path) -> None:
	_ensure_parent(out_path)
	df.to_parquet(out_path, index=False)


def create_debug_parquet(
	input_dir: Path,
	debug_output_dir: Path,
	ratio: float,
	seed: int = 42,
	include_exts: Iterable[str] = SUPPORTED_EXTS,
) -> List[Tuple[Path, Path, int]]:
	"""Create smaller Parquet files by sampling each source.

	- For .parquet: sample from the DataFrame directly.
	- For .jsonl/.json/.csv: read as DataFrame, sample, then write a .parquet.

	Returns a list of (src, dst_parquet, rows_written).
	"""
	if not (0 < ratio <= 1.0):
		raise ValueError("debug ratio must be in (0, 1]")

	written: List[Tuple[Path, Path, int]] = []
	for src in _iter_files(input_dir, include_exts):
		try:
			df = _read_as_dataframe(src)
			if len(df) == 0:
				print(f"[DEBUG] Skip empty: {src}")
				continue
			# Sample with fraction = ratio (ensures at least 1 row)
			frac = min(max(ratio, 1.0 / len(df)), 1.0)
			df_small = df.sample(frac=frac, random_state=seed).reset_index(drop=True)

			dst = _make_mirrored_path(src, input_dir, debug_output_dir, ".parquet")
			_write_parquet(df_small, dst)
			print(f"[DBG-PQ] {src} -> {dst} (rows={len(df_small)}/{len(df)} ~ {ratio:.2f})")
			written.append((src, dst, len(df_small)))
		except Exception as e:
			print(f"[WARN] Failed to create debug parquet for {src}: {e}")
	return written


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Convert datasets to JSON and optionally create debug Parquet subsets.")
	p.add_argument("--input_dir", type=Path, default=Path("./data"), help="Root directory to scan for datasets")
	p.add_argument("--output_dir", type=Path, default=Path("./data_json"), help="Where to write JSON outputs")
	p.add_argument("--include_exts", type=str, default=",".join(sorted(SUPPORTED_EXTS)), help="Comma-separated list of file extensions to include (e.g., .parquet,.jsonl,.json,.csv)")
	p.add_argument("--debug_ratio", type=float, default=0.0, help="If >0, create debug Parquet subsets with this fraction of rows")
	p.add_argument("--debug_output_dir", type=Path, default=Path("./data_debug"), help="Where to write debug Parquet subsets")
	p.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
	return p.parse_args()


def main() -> None:
	args = parse_args()
	include_exts = [e.strip() for e in args.include_exts.split(",") if e.strip()]

	input_dir: Path = args.input_dir.resolve()
	output_dir: Path = args.output_dir.resolve()
	debug_output_dir: Path = args.debug_output_dir.resolve()

	print(f"[INFO] Scanning: {input_dir}")
	print(f"[INFO] JSON out: {output_dir}")
	print(f"[INFO] Include extensions: {include_exts}")

	# 1) Convert everything to JSON
	convert_all_to_json(input_dir, output_dir, include_exts)

	# 2) Optionally create debug Parquet subsets
	if args.debug_ratio and args.debug_ratio > 0:
		print(f"[INFO] Creating debug Parquet at ratio={args.debug_ratio} into {debug_output_dir}")
		create_debug_parquet(input_dir, debug_output_dir, ratio=args.debug_ratio, seed=args.seed, include_exts=include_exts)
	else:
		print("[INFO] Debug Parquet creation skipped (use --debug_ratio > 0 to enable)")


if __name__ == "__main__":
	main()

