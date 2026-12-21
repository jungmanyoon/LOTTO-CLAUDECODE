"""Publish one trusted local model generation, including preprocessing state."""
import os
import pickle
import tempfile


def publish_snapshot(path, snapshot):
    # A failed serialization or replace must leave the last generation readable.
    temp = tempfile.NamedTemporaryFile(dir=os.path.dirname(path), prefix=".ensemble-", delete=False)
    try:
        with temp:
            pickle.dump(snapshot, temp, protocol=pickle.HIGHEST_PROTOCOL)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        if os.path.exists(temp.name):
            os.unlink(temp.name)
