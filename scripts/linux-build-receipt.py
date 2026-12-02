#!/usr/bin/env python3
"""Write the Linux package's native footage capability from Cargo build messages."""
import argparse
import hashlib
import json
from pathlib import Path


def compiled_reader(messages, legacy_reader=None):
    readers = []
    for line in messages:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # Build wrapper progress and Cargo's stderr may share the log.
        if (record.get("reason") == "build-script-executed"
                and record["package_id"].partition("#")[0].endswith("/crates/vork-render")):
            reader = dict(record["env"]).get("VORK_NATIVE_FOOTAGE_READER")
            if reader is None and legacy_reader and "vork_nvdecode" in record["cfgs"]:
                reader = legacy_reader
            readers.append(reader)
    if len(readers) != 1:
        raise ValueError("expected one vork-render build-script-executed message")
    return readers[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    requirement = parser.add_mutually_exclusive_group(required=True)
    requirement.add_argument("--requirements", type=Path)
    requirement.add_argument("--required-reader", help="empty if the source has no requirement")
    parser.add_argument("--legacy-nvdec", action="store_true",
                        help="accept the historical Cargo cfg record for pre-declaration commits")
    parser.add_argument("messages", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    required = (json.loads(args.requirements.read_text())["native_footage_reader"]
                if args.requirements else args.required_reader)
    if args.legacy_nvdec and (args.requirements or not required):
        parser.error("--legacy-nvdec is only for an explicit historical reader requirement")
    with args.messages.open() as messages:
        actual = compiled_reader(messages, required if args.legacy_nvdec else None)
    if required and actual != required:
        raise ValueError(f"Linux package requires {required}, Cargo built {actual or 'portable footage'}")
    checksum = hashlib.sha256()
    with args.binary.open("rb") as binary:
        for block in iter(lambda: binary.read(1024 * 1024), b""):
            checksum.update(block)
    args.receipt.write_text(json.dumps(dict(binary_sha256=checksum.hexdigest(),
                                           native_footage_reader=actual), sort_keys=True) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
