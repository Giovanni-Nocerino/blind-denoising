import sys, time, nbformat
from nbclient import NotebookClient
p = sys.argv[1]
nb = nbformat.read(p, as_version=4)
t0 = time.time()
NotebookClient(nb, timeout=3600, kernel_name="python3",
               resources={"metadata": {"path": __import__("os").path.dirname(p)}}).execute()
nbformat.write(nb, p)
print(f"executed {p} in {time.time()-t0:.0f}s")
