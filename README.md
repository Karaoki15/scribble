# Scribble

**English** · [Українська](README.uk.md)

A small language whose programs are ten pen strokes. [`programs/digits15.scr`](programs/digits15.scr)
reads MNIST digits in **15 bytes** (hex `0105103fcaa453f93ac8f51cea8956`).

**[Draw a digit and try it in your browser](https://scribble-mnist.vercel.app)** (the page is in Ukrainian).

![The ten strokes in the 15-byte program, for classes 0 to 9](strokes.png)

```sh
cc -O2 -std=c11 -ffp-contract=off scribble.c -lm -o scribble
./scribble programs/digits15.scr < images.raw    # 784 grey bytes per image; one digit per line
```

| Program | Bytes | Test | QMNIST-50k | Shifted | Train |
| --- | ---: | ---: | ---: | ---: | ---: |
| `digits15.scr` | 15 | 95.58% | 95.17% | 95.57% | 94.94% |
| `digits16.scr` | 16 | 95.27% | 95.23% | 95.27% | 95.11% |
| `digits17.scr` | 17 | 96.36% | 95.77% | 96.36% | 95.54% |

MNIST-C has not been run.

## How it works

1. A program of *n* bytes is one integer. Its ten digits in base floor(256^(n/10)) are ten stroke
   numbers, one per class. At 15 bytes that is 12 bits, or 4,096 possible strokes, per class.
2. A stroke is a pen with a starting direction and five turning rates. A golden-ratio sequence
   turns the stroke number into those six values.
3. Strokes and images go through the same measurements: gradient directions on a deslanted,
   scale-free grid, and where the background is enclosed by ink.
4. The interpreter wobbles 2,000 of its own random strokes to learn which measurements vary when
   the same shape is drawn twice. An image gets the class of the closest stroke.

## What is and is not in the interpreter

As in [λM](https://github.com/Gabfuwak/lambda-m), which inspired this, the classifier is built into
the language and interpreters are not counted. That rule has an obvious loophole: a language whose
empty program is a trained network. These are the limits kept here:

- **No trained data in the interpreter.** It has no tables. Every setting is in `config.h`.
- **No knowledge of digits.** All ten classes are treated alike, so relabelling the digits only
  reorders the strokes. An all-zero program scores 9.8%; eight random ones scored 3% to 20%.
- **It is not a general language.** Every program is a classifier; there is no opcode.

Things a sceptic should know:

- **The settings were tuned on MNIST training images.** Roughly 420 configurations were compared
  while developing this. Picking one of 420 carries at most about 9 bits, or 1.1 bytes, beyond the
  design choices themselves, which cannot be counted this way.
- **The random seed is 0** and was not searched.
- **The test set** was scored once, for these three programs together, after everything was frozen.
  The 15-byte program was named the main entry beforehand.
- **15 bytes is near the edge.** Train accuracy is 94.94% and chance moves a 10,000-image score by
  about 0.4 points either way. QMNIST-50k, at 95.17%, is the steadier number.

## Reproduce

```sh
python search.py DATA_DIR 15 out.scr 30    # needs numpy and torch
```

It uses the 60,000 training images only, and found the same 15 bytes again when rerun.
Answers on the test images were identical at `-O0`, `-O2` and `-O3` on an Apple M4.
Other processors have not been tested.
