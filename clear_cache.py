"""Empty the app's cache and results between test runs.

Deletes every file under these folders, keeping the folder structure so a
running app can keep writing to them:
  cache/      cached edits, ED/ES selections and model-generated masks
  results/    gifs, saved masks, metric CSVs, review list
  data/case/  image/mask/geometry files built from the loaded DICOMs

Usage:
  python clear_cache.py            # list what will be deleted, then ask
  python clear_cache.py --yes      # delete without asking
  python clear_cache.py --dry-run  # only list
"""

import argparse
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
TARGETS = ["cache", "results", os.path.join("data", "case")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", "-y", action="store_true", help="don't ask for confirmation")
    parser.add_argument("--dry-run", action="store_true", help="list what would be deleted")
    args = parser.parse_args()

    entries = []
    for target in TARGETS:
        folder = os.path.join(ROOT, target)
        for dirpath, _dirs, files in os.walk(folder):
            entries += [os.path.join(dirpath, name) for name in sorted(files)]

    if not entries:
        print("Nothing to clear.")
        return
    for path in entries:
        print("  " + os.path.relpath(path, ROOT))
    if args.dry_run:
        return
    if not args.yes and input(f"Delete these {len(entries)} file(s)? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        return

    for path in entries:
        os.remove(path)
    print(f"Deleted {len(entries)} file(s).")


if __name__ == "__main__":
    main()
