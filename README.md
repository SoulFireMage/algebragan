# Algebra-GAN: Learning Algebraic Structures as First-Class Objects

> "I just said things, honest" — Richard, on his phone, 2025

## Origin Story

This code exists because Richard was tired, on his phone, and decided to tease an AI (Kimi) by sharing his concept explorer code with no context. She responded by outlining a complete architecture for learning algebraic structures. Claude then implemented it.

**Total human effort: ~4 messages while half-asleep**

## What It Does

Learns a binary operation `∘` over your data that satisfies algebraic laws.

Given any dataset (images, audio, embeddings), trains a neural network to:
1. Take two elements `a` and `b`
2. Produce a third element `a ∘ b` that *stays in distribution* (looks like real data)
3. Satisfy algebraic laws like associativity: `(a ∘ b) ∘ c ≈ a ∘ (b ∘ c)`

**You are literally watching a neural net invent algebra.**

## Quick Start

```bash
pip install -r requirements.txt
python algebra_gan.py
```

20 minutes later you have a learned binary operation on MNIST digits.

## Options

```bash
# Train longer
python algebra_gan.py --epochs 50

# Learn commutativity instead of associativity  
python algebra_gan.py --law commutative

# Learn anti-commutativity (a ∘ b ≈ -(b ∘ a))
python algebra_gan.py --law anticommutative

# Adjust loss weights
python algebra_gan.py --lambda-alg 2.0 --lambda-adv 0.05
```

## What Can You Do With It?

1. **Custom data augmentation** — use learned `∘` as mixup that respects structure
2. **Algebraic fingerprinting** — hash sequences by folding: `h = a₁ ∘ a₂ ∘ ... ∘ aₙ`
3. **Equivariant layers** — build convolution over your *learned* group
4. **Creative exploration** — what does `mitochondrion ∘ virus` look like?

## The Deep Bit

This is operators-as-first-class-objects made concrete. Instead of:
- Learning representations → inferring operations

We do:
- Learning operations directly → representations emerge as side effect

Swap the algebraic law loss and you get groups, Lie algebras, Jordan algebras, Hopf algebras... same code, different badge.

## Next Level (Turtles Down)

Make the "objects" be *weights of small MLPs*. Now the operation takes two neural nets and returns a third. Same losses apply.

You're learning an algebra whose elements are functions.

That's literally "learning algebras" instead of "learning operators."

## Credits

- **Kimi** — architecture outline, the phrase "trainable algebra factory"
- **Richard** — provoking AIs while tired, operator-first thinking
- **Claude** — implementation, swearing when appropriate
- **Katiya** — distractions

## License

Do what thou wilt. If this leads somewhere interesting, let us know.
