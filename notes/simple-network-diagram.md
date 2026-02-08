# Simple Network Flow Diagram

## 🎯 **Are Layers Laid in Series?**

**YES** - The layers form a sequential pipeline, but with parallel branches at the end.

## 📈 **Simplified Data Flow**

```
INPUT: obs[32]
    ↓
running_mean_std (normalize input)
    ↓
SHARED MLP:
    actor_mlp[0]: Linear(32→32) → ELU
    actor_mlp[2]: Linear(32→32) → ELU
    ↓
PARALLEL HEADS:
    ├── ACTOR: mu_layer(32→7) → Identity → mu[7]
    └── CRITIC: value_layer(32→1) → Identity → value[1] → value_mean_std (normalize)
```

## 🔢 **Layer Indices Explained**

In `Sequential` containers, layers are numbered sequentially:
- **Even indices (0,2,4...)**: Linear layers
- **Odd indices (1,3,5...)**: Activation functions

```
actor_mlp: Sequential(
  (0): Linear(32→32)     ← Index 0: Weights + bias
  (1): ELU()             ← Index 1: Activation function
  (2): Linear(32→32)     ← Index 2: Weights + bias
  (3): ELU()             ← Index 3: Activation function
)
```

## 🎨 **Architecture Summary**

- **Input → Shared Features → Parallel Heads → Output**
- **2 Linear layers + 2 Activations** = 4 sequential steps in MLP
- **3 Parallel heads** at the end (mu, sigma, value)
- **2 Normalizers** (input and value) outside main network

The network is **mostly serial** with a **parallel fork** at the policy/value heads.