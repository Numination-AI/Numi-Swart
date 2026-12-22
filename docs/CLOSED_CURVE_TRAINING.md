# Closed-curve replay training

## Objective

Prepare Numi-Swart to make bounded decisions from observations, remember failed
attempts, explain a correction, and improve on the next attempt.

This is a synthetic symbolic environment. Red and green cars are abstract
agents; no physical vehicle dynamics, real road advice, or real-world driving
control is simulated.

## Training cycle

1. A fixed closed circuit contains a straight, an open curve, a tight hairpin,
   a chicane, and a finish segment.
2. Red demonstration policies intentionally choose poor paces. The simulator
   records the trajectory, the exact segment where the attempt stops, and a
   short diagnosis.
3. Each red replay becomes supervised data. The user observation includes the
   current curve and only the replay lessons available before that decision.
   The simulator's hidden safe boundary is kept out of the model input.
4. The green policy recalls the failed curve/pace combinations and selects a
   slower pace for those curve classes.
5. A green failure is replayed, converted into another supervised correction,
   added to replay memory, and used in the next attempt.
6. Training ends successfully only when the green agent completes the circuit,
   or reports budget exhaustion.

## SFT dataset

The Rust trainer produces deterministic ChatML-style JSONL. Every line includes
three messages: system instructions, an observation with prior replay lessons,
and a concise target decision. Metadata records the observed action, result,
ground-truth boundary, replay ID, and reward for offline evaluation.

The hidden boundary is not supplied in the user message, preventing direct
label leakage. Dataset size and attempt count have explicit limits.

Run:

```bash
cargo run --release --example train_closed_curve --   /tmp/numi-closed-curve.jsonl
```

Then inspect the first samples:

```bash
head -n 3 /tmp/numi-closed-curve.jsonl
```

## What this does and does not train

This environment creates reproducible demonstrations and correction examples.
It does not update Candle weights by itself. A real fine-tuning stage still
needs a differentiable training loop, optimizer, checkpoint writer, and a
separate held-out evaluation set. Until that exists, call this data generation
and policy-replay training, not completed neural fine-tuning.
