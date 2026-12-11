import os
import tempfile

# Point the DB + config at a throwaway dir so tests never touch real app data.
os.environ.setdefault("AURAFLOW_DATA_DIR", tempfile.mkdtemp(prefix="auraflow-test-"))
