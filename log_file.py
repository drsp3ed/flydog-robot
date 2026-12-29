"""One question before a CSV log of an earlier run is overwritten."""
import os


def may_write(path, ask=input):
    """True if the file is new, or the user says it may be overwritten.

    Nothing is erased here: the old file stays until the new run really starts.
    """
    if not os.path.exists(path):
        return True
    try:
        while True:
            answer = ask("%s already exists. Overwrite it? [y/n] " % path).strip().lower()
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                break
    except (EOFError, KeyboardInterrupt):       # nobody there to answer, or Ctrl+C
        print()
    print("NOT STARTED, the old file is untouched. Choose another name with --csv.",
          flush=True)
    return False
