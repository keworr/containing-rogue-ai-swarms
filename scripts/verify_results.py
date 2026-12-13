"""Verify a copied batch's hashes before server deletion, or check its exchange evidence."""

import argparse
import json
import sys
from pathlib import Path

from rogue_containment.result_backup import MANIFEST, verify_copy, verify_results, write_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write BACKUP-MANIFEST.json before copying, noting any incomplete evidence",
    )
    options.add_argument(
        "--manifest",
        type=Path,
        help="Check the copied file set and hashes against the source manifest",
    )
    args = parser.parse_args()
    try:
        if args.write_manifest:
            manifest = write_manifest(args.directory)
            result = {
                "files": len(manifest["files"]),
                "manifest": str(args.directory / MANIFEST),
                "evidence_problems": manifest["evidence_problems"],
            }
        elif args.manifest:
            result = verify_copy(args.directory, args.manifest)
        else:
            result = verify_results(args.directory)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps({"ok": True, **result}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
