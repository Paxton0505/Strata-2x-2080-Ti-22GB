# Dual RTX 2080 Ti: IQ4 experiment

This is an experimental configuration for Qwen3.8 Flash-Next Unsloth
UD-IQ4_XS-v31, not a measured speed recommendation. It uses the existing
IQ4 files and profile; it does not convert or overwrite them.

The fork starts at Strata-Turing `cd39936fd`. Its only published branch
is `main`, which already contains the changes, including:

| Commit | Change | IQ4 status |
| --- | --- | --- |
| `890b23139` | Prefill-seeded adaptation and peer profile save | Candidate, serial peer mode only |
| `27d14fe89` | Keep adaptive history on continuations | Candidate, serial peer mode |
| `920964646` | Rolling suffix cache | Candidate for repeated text; opt-in separately |
| `f063bae7b` | `STRATA_Q8_LOADX` | Q8 dense/head operations only; IQ4 gain not established |
| `4c892d032` | Fused peer prefill | **Do not enable** without checking every layer's native support |
| `cd39936fd` | Adaptive swap hysteresis and Q8 HC split | Q8-specific portions are not IQ4 expert optimizations |

The supplied IQ4 pack has mixed expert types. `STRATA_PEER_HOT_FIT`
requires every layer to be Q8/Q8; it does not activate on this pack.
`STRATA_PF_PEER_OWN` requires fused native support for **every** layer,
including the Q8-down layers; the documented Q8 result is not proof of
support for this mixed pack on sm_75. Do not copy the Q8 learned expert
profile or its 104 GiB resident budget. `STRATA_KQ256` and
`STRATA_Q8_CPU_PAIR` are not general IQ4 expert optimizations.
The tested run loaded a full expert arena, not the file-source RAM
complement needed by exchange rotation and async resident D2H. Those
flags are not included in the tuned profile.

The existing profile uses two parallel slots and a layer split.
`STRATA_ADAPT_PREFILL` requires no layer split and no batch, so merely
adding it to that profile will not activate it. The generator's `--peer`
mode instead uses GPU 0 as the main device, GPU 1 as the peer expert
cache, and one request slot. This changes concurrency and must be
benchmarked separately. It requests a 1200 MiB peer reserve: a startup
with the default 600 MiB left only 296 MiB after the prompt buffers on
this machine, so headroom must still be checked under real workloads.
`STRATA_PEER_RESIDENT` is deliberately not set:
its prefill path must first be verified for the mixed IQ4 layers, or peer
experts can fall back to file reads. `STRATA_SUFFIX_CACHE` is also
deliberately off: it retains token history across requests and may not be
appropriate for independent users.

Build the fork for this machine, then create profiles without modifying
the originals:

```sh
cmake -S engine -B build-iq4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON
cmake --build build-iq4 --target strata -j6
python3 tools/dual_2080ti_iq4.py \
  --base /path/to/strata-unsloth-ud-iq4_xs-v31-linux.json \
  --engine "$PWD/build-iq4/strata" --output /path/to/iq4-baseline.json
python3 tools/dual_2080ti_iq4.py \
  --base /path/to/strata-unsloth-ud-iq4_xs-v31-linux.json \
  --engine "$PWD/build-iq4/strata" --output /path/to/iq4-peer-baseline.json --peer
python3 tools/dual_2080ti_iq4.py \
  --base /path/to/strata-unsloth-ud-iq4_xs-v31-linux.json \
  --engine "$PWD/build-iq4/strata" --output /path/to/iq4-peer-tuned.json --peer --tune
```

The baseline keeps the source settings; both peer profiles are opt-in.
Compare peer baseline and peer tuned to isolate the flags without changing
the GPU layout or concurrency. The generator refuses to overwrite a
profile, writes each run to a separate log beside its output profile, and
does not change `user_args`.
Start one profile at a time (set `STRATA_PYTHON` if needed):

```sh
STRATA_PYTHON=/path/to/python tools/run-dual-2080ti-iq4.sh /path/to/iq4-peer-tuned.json
```

The launcher binds to `127.0.0.1:9931` by default; `STRATA_HOST` and
`STRATA_PORT` override it. Compare identical
prompts, sampling, context, warm-up, concurrency and engine build. Check
the engine log for actual activation, GPU/CPU residency, disk reads,
errors, output correctness and VRAM headroom. The Q8 benchmark's numbers
do not establish an IQ4 speedup.

## Initial local screen (2026-12-01)

With the fork at `cd39936fd`, CUDA 13.5, two 22 GiB RTX 2080 Ti cards
over NVLink, 121 GiB RAM, IQ4_XS-v31, 196608 context, MTP spec 3 and
one peer-mode slot, three short prompts of 70–73 input tokens and 200
output tokens gave the following decode rates, in order:

| Peer baseline | Initial tuned | Final tuned |
| --- | --- | --- |
| 69.1, 73.2, 73.8 tok/s | 81.3, 76.1, 73.2 tok/s | 82.7, 77.9, 83.2 tok/s |

This is one unpaired-order screen, not proof of a repeatable speedup.
The runs had the same layout and reserve; the tested tuned profile also
set exchange-rotation, resident-overlap, async-D2H and pinning flags,
which were not shown to activate on the full-arena load and were removed
for the final tuned run. Peer async, prefill-seeded adaptation and
adaptive overlap were logged as active in the final run. At startup the
tuned run reported 580 MiB free on the main GPU and 896 MiB free on the
peer; longer contexts and prefill can consume more.

Greedy response hashes differed across the A/B runs and also between two
repeats of the same simple question in the tuned run. Both simple answers
were `42`. This is not a token-parity test and does not establish output
equivalence or the reason for the differences. Test quality and a wider
range of workloads before relying on the profile.
