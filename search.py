"""Search for a Scribble program. Uses the 60,000 MNIST training images only.

    python search.py DATA_DIR BYTES OUTPUT [SECONDS] [SEED]

DATA_DIR holds train-images-idx3-ubyte and train-labels-idx1-ubyte. Features, strokes and
the metric all come from ./scribble itself, so the search sees exactly what the program does.
Needs numpy and torch; uses Apple or NVIDIA GPUs when present.
"""
import os, random, subprocess, sys, time
import numpy as np, torch

data, size, output = sys.argv[1], int(sys.argv[2]), sys.argv[3]
seconds, seed = float(sys.argv[4]) if len(sys.argv) > 4 else 100, int(sys.argv[5]) if len(sys.argv) > 5 else 1
base = int(256 ** (size / 10) + 1e-9)
dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
rnd, jobs = random.Random(seed), max(1, (os.cpu_count() or 2) - 1)
conf = dict(line.split()[1:3] for line in open("config.h") if line.startswith("#define"))
beta, sharpen = float(conf["BIAS"]), float(conf["SHARPEN"])


def run(commands, inputs=None):
    ps = [subprocess.Popen(["./scribble", *c], stdin=subprocess.PIPE if inputs else None, stdout=subprocess.PIPE) for c in commands]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(ps)) as pool:
        out = pool.map(lambda a: a[0].communicate(a[1])[0], zip(ps, inputs or [None] * len(ps)))
        return torch.tensor(np.frombuffer(b"".join(out), np.float32).copy())


images = np.fromfile(data + "/train-images-idx3-ubyte", np.uint8)[16:].reshape(-1, 784)
labels = torch.tensor(np.fromfile(data + "/train-labels-idx1-ubyte", np.uint8)[8:].astype(np.int64))
metric = run([["--metric"]])
nf = int((1 + 4 * len(metric)) ** .5 - 1) // 2
center, metric = metric[:nf], metric[nf:].view(nf, nf).double()
root = torch.linalg.cholesky((metric + metric.T) / 2).float()
z = (run([["--features"]] * jobs, [a.tobytes() for a in np.array_split(images, jobs)]).view(-1, nf) - center) @ root
q = sharpen * (run([["--strokes", str(base * i // jobs), str(base * (i + 1) // jobs)] for i in range(jobs)]).view(-1, nf) - center) @ root
order = torch.randperm(len(z), generator=torch.Generator().manual_seed(0))
z, y, q = z[order].to(dev), labels[order].to(dev), q.to(dev)
q2 = beta * (q ** 2).sum(1)
score = lambda n, ix: 2 * z[:n] @ q[ix].T - q2[ix]


def descend(b, heat, few, many, top):
    """Change one stroke at a time while the smoothed error rate falls: rank all on `few` images, decide on `many`."""
    b, rows, yy = list(b), torch.arange(many, device=dev), y[:many]
    s, table = score(many, torch.tensor(b, device=dev)), 2 * z[:few] @ q.T - q2
    ks, stale, i = rnd.sample(range(10), 10), 0, 0
    while stale < 10 and i < 120:
        k = ks[i % 10]; i += 1
        rest = torch.logsumexp(s[:, [j for j in range(10) if j != k]] * heat, 1)
        p, own = torch.exp(s[rows, yy] * heat - rest)[:, None], (yy == k)[:, None]
        g = torch.sigmoid(heat * table - rest[:few, None])
        short = torch.where(own[:few], -g, p[:few] * g).sum(0).topk(top, largest=False)[1]
        c = torch.cat([torch.tensor([b[k]], device=dev), short])
        new = score(many, c); g = torch.sigmoid(heat * new - rest[:, None])
        loss = torch.where(own, -g, p * g).sum(0); a = loss.argmin().item()
        if loss[a] < loss[0] - .05: b[k] = c[a].item(); s[:, k] = new[:, a]; stale = 0
        else: stale += 1
    return 1 - torch.softmax(s * heat, 1)[rows, yy].mean().item(), b, (s.argmax(1) == yy).float().mean().item()


start = [((q - z[y == k].mean(0)) ** 2).sum(1).argmin().item() for k in range(10)]
s = score(10000, torch.tensor(start, device=dev))
heat = 5 * min((2. ** e for e in range(-10, 4)), key=lambda t: torch.nn.functional.cross_entropy(s * t, y[:10000]).item())
found, t0 = [descend(start, heat, 2000, 16000, 24)], time.time()
while time.time() - t0 < seconds:
    b = list(min(found)[1])
    for k in rnd.sample(range(10), rnd.choice((2, 3, 4))):
        b[k] = ((q - q[b[k]]) ** 2).sum(1).topk(60, largest=False)[1][rnd.randrange(60)].item()
    found.append(descend(b, heat, 2000, 16000, 24))
loss, best, accuracy = min(descend(b, heat, 4000, len(z), 48) for _, b, _ in sorted(found)[:6])
number = 0
for stroke in reversed(best): number = number * base + stroke
open(output, "wb").write(number.to_bytes(size, "big"))
print(f"{size} bytes, train {accuracy:.3%}, strokes {best}, hex {number.to_bytes(size, 'big').hex()}")
